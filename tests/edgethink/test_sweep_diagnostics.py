"""CPU tests of the sweep's report and of the two diagnostics read beside it: the table of scored checkpoints,
what dev_math completions without ``\\boxed{}`` end on, and how long passed and failed MMLU-Pro completions are.
No model: the suites and the completions are written by hand."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from evaluation.parsing import THOUGHT_END, THOUGHT_START

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import mmlu_failure_diagnostic  # noqa: E402
import snap_sweep_report  # noqa: E402
import unboxed_answer_audit  # noqa: E402

MODULES = json.loads((REPO_ROOT / "manifests" / "gemma4_module_manifest.json").read_text(encoding="utf-8"))["modules"]
SUITES = {
    "mmlu_pro_non_math": [
        {"id": f"mm-{index}", "category": category, "question": "?", "options": ["a", "b", "c", "d"], "answer": "B"}
        for index, category in enumerate(["engineering", "engineering", "chemistry", "physics", "law"])
    ],
    "dev_math": [
        {"id": "dm-0", "problem": "1+1?", "answer": "2"},
        {"id": "dm-1", "problem": "1/2?", "answer": "\\frac{1}{2}"},
        {"id": "dm-2", "problem": "3*4?", "answer": "12"},
    ],
}


def _think(answer: str) -> str:
    return f"{THOUGHT_START}reasoning{THOUGHT_END}{answer}<turn|>"


def _record(suite: str, item_id: str, text: str, tokens: int, *, truncated: bool = False) -> dict:
    return {
        "id": f"{suite}::{item_id}", "text": text, "num_tokens": tokens, "truncated": truncated,
        "token_ids": list(range(tokens)), "thinking": True,
    }  # fmt: skip


def _completions(directory: Path, mmlu_letters: str, math: list[tuple[str, int, bool]], *, stutter: bool = False):
    """One completion per item of ``SUITES``: an option letter per MMLU-Pro item, ``(text, tokens, truncated)``
    per dev_math item. ``stutter`` opens the second completion's thought twice."""
    directory.mkdir(parents=True)
    records = [
        _record("mmlu_pro_non_math", item["id"], _think(f"The answer is ({letter})."), 100)
        for item, letter in zip(SUITES["mmlu_pro_non_math"], mmlu_letters)
    ]
    records += [
        _record("dev_math", item["id"], text, tokens, truncated=truncated)
        for item, (text, tokens, truncated) in zip(SUITES["dev_math"], math)
    ]
    if stutter:
        records[1]["text"] = THOUGHT_START + records[1]["text"]
    lines = "".join(json.dumps(record) + "\n" for record in records)
    (directory / "completions.jsonl").write_text(lines, encoding="utf-8")
    return directory


def test_the_requests_of_the_two_suites_are_copied_unchanged_and_in_order(tmp_path):
    rows = [
        {"id": "mmlu_pro_non_math::a", "max_tokens": 8192, "seed": 0},
        {"id": "ifeval::b", "max_tokens": 8192, "seed": 1},
        {"id": "dev_math::c", "max_tokens": 8192, "seed": 2},
        {"id": "bfcl_tool_use::d", "max_tokens": 8192, "seed": 3},
        {"id": "dev_math::e", "max_tokens": 8192, "seed": 4},
    ]
    source = tmp_path / "all.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    counts = snap_sweep_report.select_requests(source, tmp_path / "out" / "two.jsonl")
    assert counts == {"mmlu_pro_non_math": 1, "dev_math": 2}
    kept = (tmp_path / "out" / "two.jsonl").read_text(encoding="utf-8").splitlines()
    assert kept == [json.dumps(rows[index]) for index in (0, 2, 4)]
    # The other two suites, for the variant that completes a four-suite run.
    others = snap_sweep_report.select_requests(source, tmp_path / "out" / "rest.jsonl", ("ifeval", "bfcl_tool_use"))
    assert others == {"ifeval": 1, "bfcl_tool_use": 1}
    kept = (tmp_path / "out" / "rest.jsonl").read_text(encoding="utf-8").splitlines()
    assert kept == [json.dumps(rows[index]) for index in (1, 3)]
    with pytest.raises(ValueError, match="holds no request of .'aime'."):
        snap_sweep_report.select_requests(source, tmp_path / "out" / "none.jsonl", ("dev_math", "aime"))
    assert not (tmp_path / "out" / "none.jsonl").exists()                   # refused before anything is written


def test_the_sweep_table_scores_each_variant_with_the_frozen_scorers_and_sizes_its_assignment(tmp_path):
    config = {
        "default_bits": 3,
        "group_size": 64,
        "variants": {
            "master": {"source": "runC_master", "bits": None},
            "w4_attn": {"source": "runC_master", "bits": {"attention": 4}},
            "not_run": {"source": "runC_master", "bits": {"mlp": 4}},
            "w3_mse_g32": {"source": "stock", "bits": {}, "group_size": 32, "calibration": "mse"},
            "w4_other_suites": {"source": "stock", "bits": {"mlp": 4}, "suites": ["ifeval", "bfcl_tool_use"]},
        },
    }
    sweep = tmp_path / "sweep"
    boxed_right, boxed_wrong = _think("so \\boxed{2}"), _think("so \\boxed{5}")
    _completions(
        sweep / "master", "BBBBB",
        [(boxed_right, 900, False), (_think("\\boxed{0.5}"), 1500, False), (_think("\\boxed{12}"), 3000, False)],
    )
    _completions(
        sweep / "w4_attn", "BCBCB",
        # An answer that is right but not boxed is not valid, and a truncated completion has no answer.
        [(boxed_right, 900, False), (_think("The answer is 1/2."), 1200, False), (f"{THOUGHT_START}so", 8192, True)],
        stutter=True,
    )
    _completions(sweep / "w3_mse_g32", "BBBBC", [(boxed_right, 500, False), (boxed_wrong, 700, False)] * 2)
    search = {"mse_reduction_percent_against_rtn": 31.5, "mean_factor": 0.75}
    snap_report = {"group_size": 32, "calibration": "mse", "calibration_search": {"all": search}}
    (sweep / "w3_mse_g32" / "snap_report.json").write_text(json.dumps(snap_report), encoding="utf-8")
    (sweep / "w4_attn" / "snap_report.json").write_text(json.dumps({"group_size": 64}), encoding="utf-8")
    _completions(sweep / "w4_other_suites", "BBBBB", [(boxed_right, 10, False)] * 3)   # never read
    reference = _completions(tmp_path / "w3", "CCCCC", [(boxed_wrong, 10, False)] * 3)
    snap_sweep_report.score_variant(reference, SUITES, enforce_size=False)
    unsized = _completions(tmp_path / "other", "BBBBB", [(boxed_right, 10, False)] * 3)
    snap_sweep_report.score_variant(unsized, SUITES, enforce_size=False)

    report = snap_sweep_report.build_report(
        sweep, {"w3": reference, "other": unsized}, config, MODULES, SUITES,
        reference_bits={"w3": {}}, enforce_size=False,
    )  # fmt: skip
    assert list(report["rows"]) == ["w3", "other", "master", "w4_attn", "w3_mse_g32"]
    assert report["variants_without_completions"] == ["not_run"]
    assert report["variants_of_other_suites"] == ["w4_other_suites"]
    assert not (sweep / "w4_other_suites" / "reports.json").exists()
    assert json.loads((sweep / "w4_attn" / "reports.json").read_text(encoding="utf-8"))["dev_math"]["n"] == 3

    master, mixed, w3 = report["rows"]["master"], report["rows"]["w4_attn"], report["rows"]["w3"]
    assert master["mmlu_pro_non_math"]["accuracy"] == 1.0 and master["dev_math"]["accuracy"] == 1.0
    assert master["dev_math"]["accuracy_within_tokens"] == {"1024": pytest.approx(1 / 3), "2048": pytest.approx(2 / 3)}
    assert master["dev_math"]["mean_tokens"] == 1800 and master["dev_math"]["tokens_per_correct"] == 1800
    assert mixed["mmlu_pro_non_math"]["correct"] == 3
    assert mixed["mmlu_pro_non_math"]["by_subject"] == {
        "engineering": {"correct": 1, "n": 2}, "chemistry": {"correct": 1, "n": 1}, "physics": {"correct": 0, "n": 1},
    }  # fmt: skip
    assert mixed["dev_math"]["correct"] == 1 and mixed["dev_math"]["valid_format_rate"] == pytest.approx(1 / 3)
    assert mixed["dev_math"]["truncation_rate"] == pytest.approx(1 / 3)
    assert mixed["thought_opened_twice_in_a_row"] == {"mmlu_pro_non_math": 1, "dev_math": 0}
    assert w3["mmlu_pro_non_math"]["accuracy"] == 0.0 and w3["dev_math"]["tokens_per_correct"] == float("inf")
    # The relaxed reading takes the unboxed 1/2; the frozen score beside it is unchanged.
    assert mixed["dev_math"]["relaxed_correct_informational"] == 2 and mixed["dev_math"]["correct"] == 1
    assert mixed["dev_math"]["relaxed_accuracy_informational"] == pytest.approx(2 / 3)
    assert master["dev_math"]["relaxed_correct_informational"] == 3
    assert mixed["dev_math"]["mean_tokens_correct"] == 900
    assert mixed["dev_math"]["mean_tokens_incorrect"] == (1200 + 8192) / 2
    assert w3["dev_math"]["mean_tokens_correct"] is None and w3["dev_math"]["mean_tokens_incorrect"] == 10

    decoder_params = sum(module["param_count"] for module in MODULES if module.get("quantized"))
    assert w3["size"] == {"bpw": 3.25, "added_bytes": 0} and report["rows"]["other"]["size"] is None
    assert master["size"]["bpw"] == 16.0
    assert master["size"]["added_bytes"] == decoder_params * 2 - decoder_params * 3.25 / 8
    assert mixed["size"]["bpw"] == pytest.approx(3.401, abs=5e-4)
    assert mixed["size"]["added_bytes"] / 1e6 == pytest.approx(73.4, abs=0.05)
    # A variant's own group size sets its size, against the configuration's grid; its snap report says how its
    # scales were found.
    clipped = report["rows"]["w3_mse_g32"]
    assert clipped["size"] == {"bpw": 3.5, "added_bytes": decoder_params * 0.25 / 8}
    assert clipped["snap"] == {
        "group_size": 32, "calibration": "mse", "searched_kinds": None, "mse_reduction_percent_against_rtn": 31.5,
        "mean_factor": 0.75,
    }  # fmt: skip
    assert mixed["snap"] == {
        "group_size": 64, "calibration": "rtn", "searched_kinds": None, "mse_reduction_percent_against_rtn": None,
        "mean_factor": None,
    }  # fmt: skip
    assert master["snap"] is None and "snap" not in w3

    arms = ["master", "w4_attn", "w3_mse_g32"]
    paired = snap_sweep_report.paired_differences(report["rows"], arms, ["w3", "master"])
    assert list(paired["master"]) == ["w3"] and list(paired["w4_attn"]) == ["w3", "master"]
    gained = paired["w4_attn"]["w3"]["mmlu_pro_non_math"]
    assert gained["difference"] == pytest.approx(0.6) and gained["arm_only_correct"] == 3 and gained["n"] == 5
    lost = paired["w4_attn"]["master"]["dev_math"]
    assert lost["difference"] == pytest.approx(-2 / 3) and lost["baseline_only_correct"] == 2
    assert lost["ci95"][0] <= lost["difference"] <= lost["ci95"][1]
    assert paired["w3_mse_g32"]["master"]["mmlu_pro_non_math"]["difference"] == pytest.approx(-0.2)

    table = snap_sweep_report.markdown_table(report["rows"]).splitlines()
    assert table[0] == "| | w3 | other | master | w4_attn | w3_mse_g32 |"
    assert table[2] == "| bits per weight, decoder linears | 3.250 |  | 16.000 | 3.401 | 3.500 |"
    assert table[3].startswith("| packed MB against W3 g=64 | +0.0 |  | +")
    assert "| MMLU-Pro engineering | 0 of 2 | 2 of 2 | 2 of 2 | 1 of 2 | 2 of 2 |" in table
    assert "| dev_math tokens per correct | inf | 30 | 1,800 | 10,292 | 1,700 |" in table
    assert "| dev_math relaxed reading (informational) | 0.0% | 33.3% | 100.0% | 66.7% | 33.3% |" in table
    assert table[-2] == "| squared error against absmax scales |  |  |  |  | -31.5% |"
    assert table[-1] == "| Thought opened twice in a row, both suites | 0 | 0 | 0 | 1 | 0 |"


def test_a_clipped_scale_on_some_kinds_adds_no_packed_byte_and_the_row_names_those_kinds(tmp_path):
    config = json.loads(snap_sweep_report.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    variant, plain = (config["variants"][name] for name in ("stock_w4_attn_down_mse", "stock_w4_attn_down"))
    assert variant["calibration_by_kind"] == {"gate_proj": "mse", "up_proj": "mse"}
    size = snap_sweep_report.variant_size(variant["bits"], config, MODULES, variant.get("group_size"))
    assert size == snap_sweep_report.variant_size(plain["bits"], config, MODULES, plain.get("group_size"))
    assert size["bpw"] == pytest.approx(3.684, abs=5e-4)
    assert size["added_bytes"] / 1e6 == pytest.approx(211.0, abs=0.05)

    # The snap report of such a variant: the search ran on two kinds, and its gain is over those two only.
    kinds = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    by_kind = {kind: "mse" if kind in variant["calibration_by_kind"] else "rtn" for kind in kinds}
    search = {"mse_reduction_percent_against_rtn": 28.4, "mean_factor": 0.8}
    report = {
        "group_size": 64, "calibration": "rtn", "calibration_by_kind": by_kind,
        "calibration_search": {"all": search, "by_kind": {"gate_proj": search, "up_proj": search}},
    }  # fmt: skip
    (tmp_path / "snap_report.json").write_text(json.dumps(report), encoding="utf-8")
    snap = snap_sweep_report.snap_calibration(tmp_path)
    assert snap == {
        "group_size": 64, "calibration": "rtn", "searched_kinds": ["gate_proj", "up_proj"],
        "mse_reduction_percent_against_rtn": 28.4, "mean_factor": 0.8,
    }  # fmt: skip
    # One calibration on every kind, said kind by kind, is a uniform snap.
    report["calibration"], report["calibration_by_kind"] = "mse", {kind: "mse" for kind in kinds}
    (tmp_path / "snap_report.json").write_text(json.dumps(report), encoding="utf-8")
    assert snap_sweep_report.snap_calibration(tmp_path)["searched_kinds"] is None

    reference = _completions(tmp_path / "run", "BBBBB", [(_think("\\boxed{2}"), 10, False)] * 3)
    reports = snap_sweep_report.score_variant(reference, SUITES, enforce_size=False)
    gold = {str(item["id"]): str(item["answer"]) for item in SUITES["dev_math"]}
    row = {**snap_sweep_report.checkpoint_row(reports, reference / "completions.jsonl", gold), "size": size}
    uniform = {**snap, "searched_kinds": None}
    table = snap_sweep_report.markdown_table({"some": {**row, "snap": snap}, "all": {**row, "snap": uniform}})
    assert table.splitlines()[-2] == "| squared error against absmax scales | -28.4% on gate_proj, up_proj | -28.4% |"


def _scored(directory: Path, suite: str, rows: list[dict]) -> Path:
    """A scored run of one suite. A row is the scored item (``id``, ``correct``, ...) plus ``text`` and ``tokens``."""
    directory.mkdir(parents=True)
    items, lines = [], []
    for row in rows:
        ids = row.get("token_ids", list(range(row["tokens"])))
        items.append({key: value for key, value in row.items() if key not in ("text", "tokens", "token_ids")})
        lines.append(
            {"id": f"{suite}::{row['id']}", "text": row.get("text", ""), "num_tokens": len(ids),
             "truncated": row.get("truncated", False), "token_ids": ids}
        )  # fmt: skip
    for item in items:
        item.pop("truncated", None)
    (directory / "reports.json").write_text(json.dumps({suite: {"items": items}}), encoding="utf-8")
    (directory / "completions.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return directory


def test_the_relaxed_reader_takes_what_the_last_two_lines_of_the_answer_state():
    read = unboxed_answer_audit.relaxed_match
    assert read(_think("Work.\n\nThe final answer is $\\frac{356}{9}$."), "\\frac{356}{9}") == "\\frac{356}{9}"
    assert read(_think("Work.\n\nThe sum of the first $4n$ positive integers is 300."), "300") == "300"
    assert read(_think("Final Answer is 7066.\n\n7066"), "7066") == "7066"
    assert read(_think("$$\\text{Final Answer: } \\sqrt{13}$$"), "\\sqrt{13}") == "\\sqrt{13}"
    assert read(_think("so\n$$|PQ|_{\\min} = 3\\sqrt{5} - 5$$\n"), "3\\sqrt{5}-5") == "3\\sqrt{5} - 5"
    assert read(_think("The answer is **12**."), "12") == "12"
    assert read(_think("Selecting the simplest integer:\n$$m=1$$\n\n$m=1$"), "-1") is None
    # The gold answer three lines from the end is an intermediate value, not what the completion ends on.
    assert read(_think("First $x = 4$.\nThen we halve it.\nThe result is 2."), "4") is None
    # Nothing after the thought, or a thought that never closes: there is no answer to read.
    assert unboxed_answer_audit.relaxed_candidates(f"{THOUGHT_START}the answer is 4") == []
    assert unboxed_answer_audit.relaxed_candidates(f"{THOUGHT_START}the answer is 4{THOUGHT_END}") == []


def test_the_audit_counts_three_outcomes_and_leaves_the_frozen_score_alone(tmp_path):
    rows = [
        {"id": "a", "valid_format": True, "correct": True, "text": _think("\\boxed{2}"), "tokens": 50},
        {"id": "b", "valid_format": True, "correct": False, "text": _think("\\boxed{3}"), "tokens": 50},
        {"id": "c", "valid_format": False, "correct": False, "text": _think("The answer is 5."), "tokens": 60},
        {"id": "d", "valid_format": False, "correct": False, "text": _think("The answer is 6."), "tokens": 70},
        {"id": "e", "valid_format": False, "correct": False, "text": "<|channel>thought\nso 7", "tokens": 8192,
         "truncated": True},
        {"id": "f", "valid_format": False, "correct": False, "text": _think("$$x = \\frac{1}{2}$$"), "tokens": 80},
    ]  # fmt: skip
    run = _scored(tmp_path / "run", "dev_math", rows)
    gold = {"a": "2", "b": "2", "c": "5", "d": "9", "e": "7", "f": "0.5"}
    report = unboxed_answer_audit.audit(run, gold, sample_size=2, seed=3)
    assert report["outcomes"] == {"boxed": 2, "unboxed": 3, "truncated": 1}
    assert report["correct_with_the_frozen_scorer"] == 1
    assert report["unboxed_with_the_gold_answer_at_the_end"] == 2 and report["relaxed_correct"] == 3
    assert report["relaxed_accuracy_informational"] == 0.5
    verdicts = {entry["id"]: entry["relaxed_correct"] for entry in report["unboxed"]}
    assert verdicts == {"c": True, "d": False, "f": True}
    assert all(entry["thought_closed"] for entry in report["unboxed"])
    sample = report["sample"]
    assert sample["n"] == 2 and all(entry["completion_end"].endswith("<turn|>") for entry in sample["items"])
    again = unboxed_answer_audit.audit(run, gold, sample_size=2, seed=3)
    assert [entry["id"] for entry in again["sample"]["items"]] == [entry["id"] for entry in sample["items"]]
    assert "| c |" in unboxed_answer_audit.markdown(unboxed_answer_audit.audit(run, gold, sample_size=3))

    # How long the correct and the incorrect completions are: by the scorer, then with the two relaxed answers.
    lengths = report["lengths_by_correctness"]
    assert lengths["strict"]["correct"]["n"] == 1 and lengths["strict"]["correct"]["mean_tokens"] == 50
    assert lengths["strict"]["incorrect"]["n"] == 5
    assert lengths["strict"]["incorrect"]["mean_tokens"] == (50 + 60 + 70 + 8192 + 80) / 5
    assert lengths["strict"]["incorrect"]["median_tokens"] == 70
    assert lengths["relaxed"]["correct"]["n"] == 3
    assert lengths["relaxed"]["correct"]["mean_tokens"] == (50 + 60 + 80) / 3
    assert lengths["relaxed"]["incorrect"]["n"] == 3 and lengths["relaxed"]["incorrect"]["truncation_rate"] == 1 / 3
    row = unboxed_answer_audit.lengths_row("run", report)
    assert row == "| run | 1: 50 / 50 | 5: 1,690 / 70 | 3: 63 / 60 | 3: 2,771 / 70 |"
    # The completions may sit in another file than the reports' directory.
    elsewhere = tmp_path / "elsewhere.jsonl"
    (run / "completions.jsonl").rename(elsewhere)
    moved = unboxed_answer_audit.audit(run, gold, sample_size=2, seed=3, completions_file=elsewhere)
    assert moved["lengths_by_correctness"] == lengths and moved["relaxed_correct"] == 3


def test_passed_and_failed_completions_are_measured_per_subject_and_together(tmp_path):
    looping = [1, 2, 3, 4, 5, 6, 7, 8] * 20
    run = _scored(
        tmp_path / "run", "mmlu_pro_non_math",
        [
            {"id": "q0", "subject": "physics", "correct": True, "tokens": 100},
            {"id": "q1", "subject": "physics", "correct": True, "tokens": 300},
            {"id": "q2", "subject": "physics", "correct": False, "tokens": 8192, "truncated": True},
            {"id": "q3", "subject": "chemistry", "correct": False, "tokens": 160, "token_ids": looping},
            {"id": "q4", "subject": "chemistry", "correct": False, "tokens": 400},
            {"id": "q5", "subject": "law", "correct": True, "tokens": 9},
        ],
    )  # fmt: skip
    teacher = _scored(
        tmp_path / "bf16", "mmlu_pro_non_math",
        [
            {"id": name, "subject": subject, "correct": name != "q0", "tokens": 100 * (index + 1)}
            for index, (name, subject) in enumerate(
                [("q0", "physics"), ("q1", "physics"), ("q2", "physics"), ("q3", "chemistry"), ("q4", "chemistry"),
                 ("q5", "law")]
            )
        ],
    )  # fmt: skip
    lengths = mmlu_failure_diagnostic.subject_lengths(run, teacher, ["physics", "chemistry"])
    together, physics, chemistry = (lengths["run"][name] for name in ("all", "physics", "chemistry"))
    assert (together["passed"]["n"], together["failed"]["n"]) == (2, 3)               # law is not asked for
    assert together["passed"]["mean_tokens"] == 200 and together["passed"]["median_tokens"] == 200
    assert together["passed"]["truncation_rate"] == 0.0
    assert together["failed"]["mean_tokens"] == (8192 + 160 + 400) / 3 and together["failed"]["median_tokens"] == 400
    assert together["failed"]["p90_tokens"] == 8192
    assert together["failed"]["truncation_rate"] == pytest.approx(1 / 3)
    assert physics["failed"] == {
        "n": 1, "mean_tokens": 8192, "median_tokens": 8192, "p90_tokens": 8192, "truncation_rate": 1.0,
        "mean_repeated_share": 0.0,
    }  # fmt: skip
    assert chemistry["passed"] == {"n": 0}
    assert chemistry["failed"]["mean_repeated_share"] > 0.4                           # one of the two loops
    # The teacher by its own outcomes, then on the items the run passed and failed.
    assert lengths["bf16"]["all"]["failed"]["n"] == 1 and lengths["bf16"]["all"]["failed"]["mean_tokens"] == 100
    theirs = lengths["bf16_on_the_runs_outcomes"]["all"]
    assert theirs["passed"]["mean_tokens"] == 150 and theirs["failed"]["mean_tokens"] == 400
    table = mmlu_failure_diagnostic.lengths_markdown(lengths)
    assert "| chemistry | the run | passed (its own) | 0 | | | | |" in table
    assert "| all | BF16 | failed (the run's) | 3 | 400 | 400 | 500 | 0.0% | 0.0% |" in table

    with pytest.raises(ValueError, match="no scored item of biology"):
        mmlu_failure_diagnostic.subject_lengths(run, teacher, ["physics", "biology"])

    # The four cells of the paired outcome: the teacher misses q0 only, the run misses q2, q3 and q4.
    paired = lengths["paired"]
    assert {cell: entry["n"] for cell, entry in paired["all"].items()} == {
        "both_pass": 1, "bf16_only_pass": 3, "run_only_pass": 1, "both_fail": 0,
    }  # fmt: skip
    assert sum(entry["n"] for entry in paired["physics"].values()) == 3
    kept = paired["all"]["both_pass"]
    assert kept["run"]["mean_tokens"] == 300 and kept["bf16"]["mean_tokens"] == 200
    lost = paired["all"]["bf16_only_pass"]
    assert lost["run"]["mean_tokens"] == (8192 + 160 + 400) / 3 and lost["bf16"]["mean_tokens"] == 400
    assert lost["run"]["truncation_rate"] == pytest.approx(1 / 3) and lost["bf16"]["truncation_rate"] == 0.0
    assert paired["all"]["run_only_pass"]["run"]["mean_tokens"] == 100
    assert paired["all"]["both_fail"] == {"n": 0, "bf16": {"n": 0}, "run": {"n": 0}}
    table = mmlu_failure_diagnostic.paired_markdown(lengths).splitlines()
    assert "| bf16_only_pass | 3 | the run | 2,917 | 400 | 8,192 | 33.3% |" in table
    assert "| both_fail | 0 | BF16 | | | | |" in table and len(table) == 2 + 8
