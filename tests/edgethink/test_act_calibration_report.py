"""CPU tests of the calibration job's side-by-side table: what it joins, what it refuses and what it prints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import act_calibration_report as report  # noqa: E402


def _errors(plain: float, weighted: float) -> dict:
    return {
        "layers": 2,
        "relative_squared_error": {"of_sums": plain, "mean_over_layers": plain * 2},
        "relative_weighted_squared_error": {"of_sums": weighted, "mean_over_layers": weighted * 2},
    }


def _snap(plain: float, weighted: float, *, searched: bool = True) -> dict:
    snap = {
        "group_size": 32, "bits_by_kind": {"gate_proj": 3, "up_proj": 3},
        "calibration_by_kind": {"gate_proj": "act", "up_proj": "act"}, "snapped_decoder_linear_sha256": "ab" * 32,
        "snap_error": {
            "weighted_by": "the mean squared input of each channel", "all": _errors(plain, weighted),
            "by_kind": {"gate_proj": _errors(plain, weighted / 2), "up_proj": _errors(plain, weighted * 2)},
        },
    }  # fmt: skip
    if searched:
        snap["calibration_search"] = {"all": {"mean_factor": 0.81}}
    return snap


def _probe_entry(kl: float) -> dict:
    block = {"rows": 32, "tokens": 5000, "mean_kl": kl, "mean_of_row_means": kl * 1.5,
             "same_top_token_as_the_teacher": 0.5}  # fmt: skip
    groups = {"math": {**block, "mean_kl": kl * 2}, "general_qa": {**block, "mean_kl": kl / 2}}
    return {"all": block, "by_group": groups}


def _scores(mmlu: float, math: float) -> dict:
    return {
        "size": {"bpw": 3.5, "added_bytes": 0},
        "mmlu_pro_non_math": {
            "accuracy": mmlu, "valid_format_rate": 0.9, "truncation_rate": 0.25,
            "by_subject": {subject: {"correct": 3, "n": 20} for subject in report.STEM_SUBJECTS},
        },
        "dev_math": {
            "accuracy": math, "relaxed_accuracy_informational": math + 0.1, "valid_format_rate": 0.4,
            "accuracy_within_tokens": {"1024": 0.01, "2048": 0.02}, "mean_tokens": 4321.4, "tokens_per_correct": 9e4,
            "mean_tokens_correct": 2100.2, "mean_tokens_incorrect": None, "truncation_rate": 0.125,
        },
        "thought_opened_twice_in_a_row": {"mmlu_pro_non_math": 2, "dev_math": 5},
    }  # fmt: skip


def _pair(difference: float) -> dict:
    return {"difference": difference, "ci95": [difference - 0.05, difference + 0.05], "arm_only_correct": 9,
            "baseline_only_correct": 4, "n": 240}  # fmt: skip


def _job(tmp_path: Path) -> tuple[Path, dict]:
    directory = tmp_path / "act_full"
    directory.mkdir()
    snaps = {"ptq": _snap(0.08, 0.06, searched=False), "mse": _snap(0.05, 0.04), "act": _snap(0.055, 0.03)}
    for name, snap in snaps.items():
        (directory / f"{name}.snap_report.json").write_text(json.dumps(snap), encoding="utf-8")
    probe = {"rows": 32, "scored_tokens": 5000,
             "students": {"ptq": _probe_entry(2.0), "mse": _probe_entry(1.0), "act": _probe_entry(0.75)}}  # fmt: skip
    (directory / "probe_kl.json").write_text(json.dumps(probe), encoding="utf-8")
    sweep = {
        "rows": {"w4": _scores(0.633, 0.433), "mse": _scores(0.458, 0.013), "act": _scores(0.5, 0.02)},
        "paired_differences": {
            "mse": {"w4": {"mmlu_pro_non_math": _pair(-0.133), "dev_math": _pair(-0.413)}},
            "act": {"mse": {"mmlu_pro_non_math": _pair(0.042), "dev_math": _pair(0.007)},
                    "w4": {"mmlu_pro_non_math": _pair(-0.133), "dev_math": _pair(-0.413)}},
        },
    }  # fmt: skip
    return directory, sweep


def test_a_row_joins_the_snap_the_probe_and_the_scores_of_a_variant_and_keeps_the_probes_order(tmp_path):
    directory, sweep = _job(tmp_path)
    table = report.build_table(directory, sweep, ["mse", "w4"])
    assert list(table["rows"]) == ["ptq", "mse", "act"] and list(table["references"]) == ["w4"]
    assert table["probe"] == {"rows": 32, "scored_tokens": 5000}
    act = table["rows"]["act"]
    assert act["relative_squared_error"] == {"of_sums": 0.055, "mean_over_layers": 0.11}
    assert act["relative_weighted_squared_error"] == {"of_sums": 0.03, "mean_over_layers": 0.06}
    assert act["relative_weighted_squared_error_by_kind"] == {"gate_proj": 0.015, "up_proj": 0.06}
    assert act["probe"]["mean_kl"] == 0.75 and act["probe"]["mean_of_row_means"] == 1.125
    assert act["probe"]["mean_kl_by_group"] == {"math": 1.5, "general_qa": 0.375}
    assert act["mean_clip_factor"] == 0.81 and table["rows"]["ptq"]["mean_clip_factor"] is None
    assert act["scores"] == sweep["rows"]["act"] and list(act["paired"]) == ["mse", "w4"]
    assert list(table["rows"]["mse"]["paired"]) == ["w4"]  # a variant is not paired to itself
    assert table["rows"]["ptq"]["scores"] is None and "paired" not in table["rows"]["ptq"]  # probed, never served
    assert table["rows"]["mse"]["scores"] == sweep["rows"]["mse"]


def test_the_table_is_refused_when_a_report_or_a_pairing_is_missing(tmp_path):
    directory, sweep = _job(tmp_path)
    with pytest.raises(ValueError, match="the sweep report scored no .'w5'."):
        report.build_table(directory, sweep, ["w5"])
    unpaired = {**sweep, "paired_differences": {"act": sweep["paired_differences"]["act"]}}
    with pytest.raises(ValueError, match="pairs mse to no .'w4'."):
        report.build_table(directory, unpaired, ["w4"])  # mse was scored and is paired to nothing
    (directory / "mse.snap_report.json").unlink()
    with pytest.raises(ValueError, match="mse was probed and has no snap report"):
        report.build_table(directory, sweep, [])
    unweighted = _snap(0.05, 0.04)
    del unweighted["snap_error"]["all"]["relative_weighted_squared_error"]
    with pytest.raises(ValueError, match="no activation-weighted error"):
        report.calibration_row(unweighted, _probe_entry(1.0))


def test_the_printed_table_has_a_column_per_variant_and_reference_and_empty_cells_where_nothing_was_measured(tmp_path):
    directory, sweep = _job(tmp_path)
    table = report.build_table(directory, sweep, ["mse", "w4"])
    lines = {line.split(" | ")[0].strip("| "): [cell.strip(" |") for cell in line.split(" | ")[1:]]
             for line in report.markdown_table(table).splitlines()}  # fmt: skip
    assert lines[""] == ["ptq", "mse", "act", "w4"]
    assert lines["bits per weight, decoder linears"] == ["", "3.500", "3.500", "3.500"]
    assert lines["weight error, of sums"] == ["8.000%", "5.000%", "5.500%", ""]
    assert lines["activation-weighted error, of sums"] == ["6.000%", "4.000%", "3.000%", ""]
    assert lines["activation-weighted error, mean over layers"] == ["12.000%", "8.000%", "6.000%", ""]
    assert lines["probe KL(pT || pQ), mean over tokens, nats"] == ["2.0000", "1.0000", "0.7500", ""]
    assert lines["probe KL(pT || pQ), mean over rows, nats"] == ["3.0000", "1.5000", "1.1250", ""]
    assert lines["MMLU-Pro non-math"] == ["", "45.8%", "50.0%", "63.3%"]
    assert lines["MMLU-Pro physics"] == ["", "3 of 20", "3 of 20", "3 of 20"]
    assert lines["dev_math, frozen scorer"] == ["", "1.3%", "2.0%", "43.3%"]
    assert lines["dev_math, relaxed reading (informational)"] == ["", "11.3%", "12.0%", "53.3%"]
    assert lines["dev_math A(1024)"] == ["", "1.0%", "1.0%", "1.0%"]
    assert lines["dev_math mean tokens, correct"] == ["", "2,100", "2,100", "2,100"]
    assert lines["dev_math mean tokens, incorrect"] == ["", "", "", ""]  # no incorrect answer: no mean
    assert lines["Thought opened twice in a row, both suites"] == ["", "7", "7", "7"]
    paired = report.paired_lines(table)
    assert paired[0] == (
        "mse minus w4, MMLU-Pro non-math: -13.3 points, 95% CI [-18.3, -8.3], 9 gained and 4 lost of 240"
    )
    assert "act minus mse, MMLU-Pro non-math: +4.2 points, 95% CI [-0.8, +9.2], 9 gained and 4 lost of 240" in paired
    assert len(paired) == 6


def test_the_command_writes_the_table_it_prints(tmp_path, capsys):
    directory, sweep = _job(tmp_path)
    sweep_path, out = tmp_path / "sweep.json", tmp_path / "out" / "table.json"
    sweep_path.write_text(json.dumps(sweep), encoding="utf-8")
    base = ["--calibration-dir", str(directory), "--sweep-report", str(sweep_path), "--out", str(out)]
    assert report.main(base) == 0
    printed = capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8")) == report.build_table(directory, sweep, [])
    assert "| activation-weighted error, of sums | 6.000% | 4.000% | 3.000% |" in printed
    assert printed.isascii()
    with pytest.raises(SystemExit, match="the sweep report scored no .'w5'."):
        report.main([*base, "--pair-against", "w5"])
