"""The snaps of a calibration job side by side: weight error, activation-weighted error, teacher KL and scores.

    python scripts/edgethink/act_calibration_report.py --calibration-dir artifacts/act_calibration/act_full \
        --sweep-report artifacts/gate4_mixed_sweep/act_report.json --pair-against stock_w3_mse_g32 \
        --out artifacts/act_calibration/act_full/table.json

Joins what ``hf_jobs_act_calibration.py`` brought back (each variant's snap report and ``probe_kl.json``) with the
rows and paired differences ``snap_sweep_report.py score`` wrote. It scores nothing itself; a variant that was
probed and never served has no scores, and its cells stay empty.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SNAP_REPORT_SUFFIX = ".snap_report.json"
PROBE_NAME = "probe_kl.json"
SUITE_LABELS = {"mmlu_pro_non_math": "MMLU-Pro non-math", "dev_math": "dev_math"}
STEM_SUBJECTS = ("engineering", "chemistry", "physics")
BUDGETS = ("1024", "2048")


def calibration_row(snap: Mapping[str, Any], probe: Mapping[str, Any]) -> dict[str, Any]:
    """What a variant's snap report and its entry of the probe say, without the per-layer detail.

    Raises ``ValueError`` when the snap was not handed the moments, so that it reports no weighted error.
    """
    errors = snap["snap_error"]
    if "relative_weighted_squared_error" not in errors["all"]:
        raise ValueError("the snap report holds no activation-weighted error: the snap read no moments")
    search = snap.get("calibration_search", {}).get("all")
    return {
        "group_size": snap["group_size"],
        "bits_by_kind": snap["bits_by_kind"],
        "calibration_by_kind": snap["calibration_by_kind"],
        "snapped_decoder_linear_sha256": snap["snapped_decoder_linear_sha256"],
        "relative_squared_error": errors["all"]["relative_squared_error"],
        "relative_weighted_squared_error": errors["all"]["relative_weighted_squared_error"],
        "relative_weighted_squared_error_by_kind": {
            kind: entry["relative_weighted_squared_error"]["of_sums"] for kind, entry in errors["by_kind"].items()
        },
        "mean_clip_factor": search["mean_factor"] if search else None,
        "probe": {
            "rows": probe["all"]["rows"],
            "tokens": probe["all"]["tokens"],
            "mean_kl": probe["all"]["mean_kl"],
            "mean_of_row_means": probe["all"]["mean_of_row_means"],
            "same_top_token_as_the_teacher": probe["all"]["same_top_token_as_the_teacher"],
            "mean_kl_by_group": {group: entry["mean_kl"] for group, entry in probe["by_group"].items()},
        },
    }


def build_table(
    calibration_dir: Path, sweep_report: Mapping[str, Any], pair_against: Sequence[str] = ()
) -> dict[str, Any]:
    """A row per probed variant, in the probe's order, and under ``references`` each baseline it is paired to.

    Raises ``ValueError`` for a probed variant without a snap report, and for a baseline that was not scored or
    that a served variant was not paired to.
    """
    probe = json.loads((calibration_dir / PROBE_NAME).read_text(encoding="utf-8"))
    scored, paired = sweep_report["rows"], sweep_report.get("paired_differences", {})
    absent = [label for label in pair_against if label not in scored]
    if absent:
        raise ValueError(f"the sweep report scored no {absent}")
    rows: dict[str, Any] = {}
    for name, entry in probe["students"].items():
        path = calibration_dir / f"{name}{SNAP_REPORT_SUFFIX}"
        if not path.exists():
            raise ValueError(f"{name} was probed and has no snap report in {calibration_dir}")
        rows[name] = calibration_row(json.loads(path.read_text(encoding="utf-8")), entry)
        rows[name]["scores"] = scored.get(name)
        if name in scored:
            missing = [label for label in pair_against if label != name and label not in paired.get(name, {})]
            if missing:
                raise ValueError(f"the sweep report pairs {name} to no {missing}")
            rows[name]["paired"] = {label: paired[name][label] for label in pair_against if label != name}
    return {
        "probe": {"rows": probe["rows"], "scored_tokens": probe["scored_tokens"]},
        "rows": rows,
        "references": {label: scored[label] for label in pair_against if label not in rows},
    }


def _percent(value: Optional[float], digits: int = 1) -> str:
    return "" if value is None else f"{100 * value:.{digits}f}%"


def _count(entry: Mapping[str, int]) -> str:
    return f"{entry['correct']} of {entry['n']}"


def _tokens(value: Optional[float]) -> str:
    return "" if value is None else "inf" if value == float("inf") else f"{value:,.0f}"


def markdown_table(table: Mapping[str, Any]) -> str:
    """One column per variant, then one per reference; a cell is empty where a column has no such number."""
    columns = {**table["rows"], **{label: {"scores": scores} for label, scores in table["references"].items()}}

    def line(name: str, cell) -> str:
        return f"| {name} | " + " | ".join(cell(column) for column in columns.values()) + " |"

    def snap(key: str, part: str, form):
        return lambda column: form(column[key][part]) if key in column else ""

    def probe(part: str, form):
        return lambda column: form(column["probe"][part]) if "probe" in column else ""

    def score(suite: str, form):
        return lambda column: form(column["scores"][suite]) if column.get("scores") else ""

    def size(column: Mapping[str, Any]) -> str:
        scores = column.get("scores") or {}
        return f"{scores['size']['bpw']:.3f}" if scores.get("size") else ""

    def stutters(column: Mapping[str, Any]) -> str:
        scores = column.get("scores")
        return str(sum(scores["thought_opened_twice_in_a_row"].values())) if scores else ""

    def nats(value: float) -> str:
        return f"{value:.4f}"

    lines = ["| | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    lines.append(line("bits per weight, decoder linears", size))
    lines.append(line("weight error, of sums", snap("relative_squared_error", "of_sums", lambda v: _percent(v, 3))))
    lines.append(line(
        "weight error, mean over layers", snap("relative_squared_error", "mean_over_layers", lambda v: _percent(v, 3))
    ))
    for part, name in (("of_sums", "of sums"), ("mean_over_layers", "mean over layers")):
        lines.append(line(
            f"activation-weighted error, {name}",
            snap("relative_weighted_squared_error", part, lambda v: _percent(v, 3)),
        ))
    lines.append(line("probe KL(pT || pQ), mean over tokens, nats", probe("mean_kl", nats)))
    lines.append(line("probe KL(pT || pQ), mean over rows, nats", probe("mean_of_row_means", nats)))
    lines.append(line("probe top token as the teacher's", probe("same_top_token_as_the_teacher", _percent)))
    lines.append(line("MMLU-Pro non-math", score("mmlu_pro_non_math", lambda s: _percent(s["accuracy"]))))
    for subject in STEM_SUBJECTS:
        lines.append(line(
            f"MMLU-Pro {subject}",
            score("mmlu_pro_non_math", lambda s, subject=subject: _count(s["by_subject"][subject])),
        ))
    lines.append(line("MMLU-Pro valid format", score("mmlu_pro_non_math", lambda s: _percent(s["valid_format_rate"]))))
    lines.append(line("dev_math, frozen scorer", score("dev_math", lambda s: _percent(s["accuracy"]))))
    lines.append(line(
        "dev_math, relaxed reading (informational)",
        score("dev_math", lambda s: _percent(s["relaxed_accuracy_informational"])),
    ))
    for budget in BUDGETS:
        lines.append(line(
            f"dev_math A({budget})",
            score("dev_math", lambda s, budget=budget: _percent(s["accuracy_within_tokens"][budget])),
        ))
    lines.append(line("dev_math valid format", score("dev_math", lambda s: _percent(s["valid_format_rate"]))))
    lines.append(line("dev_math mean tokens", score("dev_math", lambda s: _tokens(s["mean_tokens"]))))
    lines.append(line("dev_math mean tokens, correct", score("dev_math", lambda s: _tokens(s["mean_tokens_correct"]))))
    lines.append(line(
        "dev_math mean tokens, incorrect", score("dev_math", lambda s: _tokens(s["mean_tokens_incorrect"]))
    ))
    lines.append(line("dev_math truncated", score("dev_math", lambda s: _percent(s["truncation_rate"]))))
    lines.append(line("MMLU-Pro truncated", score("mmlu_pro_non_math", lambda s: _percent(s["truncation_rate"]))))
    lines.append(line("Thought opened twice in a row, both suites", stutters))
    return "\n".join(lines)


def paired_lines(table: Mapping[str, Any]) -> list[str]:
    """``variant minus baseline`` in points with its 95% interval, a line per served variant, baseline and suite."""
    lines = []
    for name, row in table["rows"].items():
        for baseline, suites in row.get("paired", {}).items():
            for suite, pair in suites.items():
                low, high = pair["ci95"]
                lines.append(
                    f"{name} minus {baseline}, {SUITE_LABELS.get(suite, suite)}: {100 * pair['difference']:+.1f} "
                    f"points, 95% CI [{100 * low:+.1f}, {100 * high:+.1f}], {pair['arm_only_correct']} gained and "
                    f"{pair['baseline_only_correct']} lost of {pair['n']}"
                )
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calibration-dir", type=Path, required=True, help="the reports of one calibration job")
    parser.add_argument("--sweep-report", type=Path, required=True, help="what snap_sweep_report.py score wrote")
    parser.add_argument("--pair-against", nargs="*", default=[], metavar="LABEL", help="baselines of that report")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    sweep_report = json.loads(args.sweep_report.read_text(encoding="utf-8"))
    try:
        table = build_table(args.calibration_dir, sweep_report, args.pair_against)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(markdown_table(table))
    print()
    print("\n".join(paired_lines(table)))
    print(f"\nsaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
