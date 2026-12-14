"""CPU tests of the three-way diagnostic's prefix sets and report: the sampling and masking of Set A, the rows of
Set B, rank statistics against hand arithmetic, and the 2x2 strata and pass/fail association on made-up positions."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import three_way_report as report_module  # noqa: E402
import three_way_scorer as scorer  # noqa: E402
import token_balanced_mix as mixer  # noqa: E402
from evaluation.gemma4_tokenizer import NO_THINK_SENTINEL, LocalGemma4Tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return LocalGemma4Tokenizer.from_pretrained(local_files_only=True)
    except Exception as error:  # the tokenizer files are read from the local cache only
        pytest.skip(f"the Gemma 4 tokenizer is not in the local cache: {error}")


class _CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(character) for character in text]


def _statistics(counts: dict[str, tuple[int, int]]) -> list[dict]:
    """``counts[category] = (thinking rows, plain rows)``; every third row of a category is a repeated copy."""
    rows = []
    for category, (thinking, plain) in counts.items():
        for index in range(thinking + plain):
            rows.append({
                "id": f"{category}/{index:03d}/{'on' if index < thinking else 'off'}", "category": category,
                "thinking": index < thinking, "rendered_tokens": 100 + index, "supervised_tokens": 50,
            })  # fmt: skip
        rows.append({"id": f"{category}/000/on#2", "category": category, "thinking": True, "rendered_tokens": 90,
                     "supervised_tokens": 40})  # fmt: skip
        rows.append({"id": f"{category}/long/on", "category": category, "thinking": True,
                     "rendered_tokens": report_module.TRAINER_MAX_LENGTH + 1, "supervised_tokens": 8000})  # fmt: skip
    return rows


def test_label_spans_are_the_runs_of_supervised_labels():
    ignore = mixer.IGNORE_INDEX
    assert report_module.label_spans([ignore, 5, 6, ignore, ignore, 7]) == [[1, 3], [5, 6]]
    assert report_module.label_spans([ignore, ignore]) == []
    assert report_module.label_spans([4]) == [[0, 1]]


def test_sample_mix_ids_is_balanced_seeded_and_keeps_each_categorys_thinking_share():
    statistics = _statistics({category: (10, 30) for category in mixer.CATEGORIES})
    chosen = report_module.sample_mix_ids(statistics, 8)
    assert {category: len(ids) for category, ids in chosen.items()} == {category: 8 for category in mixer.CATEGORIES}
    for ids in chosen.values():
        assert sum(row_id.endswith("/on") for row_id in ids) == 2  # 10 of 40 rows think: 2 of 8
        assert not any("#" in row_id or "/long/" in row_id for row_id in ids)
    assert chosen == report_module.sample_mix_ids(statistics, 8)
    assert chosen != report_module.sample_mix_ids(statistics, 8, seed=1)
    with pytest.raises(ValueError, match="too few"):
        report_module.sample_mix_ids(statistics, 50)


def _mix_row(row_id: str, category: str, *, thinking: bool) -> dict:
    messages = [{"role": "user", "content": f"Question of {row_id}?"}]
    answer = {"role": "assistant", "content": f"Answer of {row_id}."}
    if thinking:
        answer["reasoning_content"] = "Some thought."
    else:
        messages.insert(0, {"role": "system", "content": NO_THINK_SENTINEL})
    return {"id": row_id, "category": category, "source": "test", "messages": json.dumps([*messages, answer]),
            "tools": None}  # fmt: skip


def _mix_dir(directory: Path, per_category: int = 4) -> Path:
    directory.mkdir()
    rows, statistics = [], []
    for category in mixer.CATEGORIES:
        for index in range(per_category):
            thinking = index % 2 == 0
            row_id = f"{category}/{index}/{'on' if thinking else 'off'}"
            rows.append(_mix_row(row_id, category, thinking=thinking))
            statistics.append({"id": row_id, "category": category, "thinking": thinking, "rendered_tokens": 60,
                               "supervised_tokens": 20})  # fmt: skip
    (directory / "mix.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (directory / "row_stats.jsonl").write_text("".join(json.dumps(row) + "\n" for row in statistics), "utf-8")
    return directory


def test_set_a_scores_the_assistants_tokens_of_the_trainers_rendering(tmp_path, tokenizer):
    rows = report_module.build_set_a(_mix_dir(tmp_path / "mix"), tokenizer, per_category=2)
    assert len(rows) == 8 and {row["set"] for row in rows} == {"A"}
    assert sorted({row["group"] for row in rows}) == sorted(mixer.CATEGORIES)
    for row in rows:
        (start, end), = row["spans"]
        scorer.validate_row(row)
        assert tokenizer.decode(row["input_ids"][start - 3 : start]) == "<|turn>model\n"  # the header is not scored
        scored = tokenizer.decode(row["input_ids"][start:end])
        assert scored.endswith(f"Answer of {row['id']}.<turn|>")
        assert scored.startswith("<|channel>thought\nSome thought.") is row["id"].endswith("/on")
        assert "Question of" not in scored
        assert tokenizer.decode(row["input_ids"][end:]) == "\n"


def test_set_a_shrinks_to_the_token_limit_and_refuses_an_impossible_one(tmp_path, tokenizer):
    mix = _mix_dir(tmp_path / "mix")
    two = report_module.build_set_a(mix, tokenizer, per_category=2)
    one = report_module.build_set_a(mix, tokenizer, per_category=2, max_tokens=report_module.scored_tokens(two) - 1)
    assert len(one) == 4 and report_module.scored_tokens(one) < report_module.scored_tokens(two)
    with pytest.raises(ValueError, match="no sample"):
        report_module.build_set_a(mix, tokenizer, per_category=2, max_tokens=3)


def _run_dir(directory: Path, *, prompt_tokens_off: bool = False) -> tuple[Path, Path]:
    directory.mkdir()
    subjects = ["engineering", "chemistry", "physics", "law", "engineering"]
    mmlu = [{"id": f"mm-{i}", "subject": subject, "correct": i % 2 == 0} for i, subject in enumerate(subjects)]
    math_items = [{"id": f"dm-{i}", "correct": i < 4} for i in range(10)]
    reports = {"mmlu_pro_non_math": {"items": mmlu}, "dev_math": {"items": math_items}}
    (directory / "reports.json").write_text(json.dumps(reports), encoding="utf-8")
    requests, completions = [], []
    for suite, items in (("mmlu_pro_non_math", mmlu), ("dev_math", math_items)):
        for index, item in enumerate(items):
            record_id, prompt = f"{suite}::{item['id']}", f"<bos>prompt {item['id']}"
            requests.append({"id": record_id, "prompt": prompt})
            completions.append({
                "id": record_id, "token_ids": list(range(1000, 1005 + index)), "truncated": index == 9,
                "prompt_tokens": len(prompt) + int(prompt_tokens_off),
            })  # fmt: skip
    (directory / "completions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in completions), "utf-8")
    requests_file = directory / "requests.jsonl"
    requests_file.write_text("".join(json.dumps(row) + "\n" for row in requests), encoding="utf-8")
    return directory, requests_file


def test_set_b_takes_every_stem_item_and_a_seeded_dev_math_sample_by_outcome(tmp_path):
    run_dir, requests_file = _run_dir(tmp_path / "run")
    rows = report_module.build_set_b(run_dir, requests_file, _CharTokenizer(), dev_math_per_outcome=3)
    groups = [row["group"] for row in rows]
    assert groups.count("mmlu_stem/passed") == 3 and groups.count("mmlu_stem/failed") == 1  # mm-3 is law
    assert groups.count("dev_math/passed") == 3 and groups.count("dev_math/failed") == 3
    assert not any(row["id"].endswith("mm-3") for row in rows)
    for row in rows:
        prompt = [ord(character) for character in f"<bos>prompt {row['id'].split('::')[1]}"]
        (start, end), = row["spans"]
        assert row["input_ids"][:start] == prompt and start == len(prompt) and end == len(row["input_ids"])
        assert row["input_ids"][start] == 1000 and row["set"] == "B"
        assert row["passed"] is (row["group"].endswith("passed"))
    again = report_module.build_set_b(run_dir, requests_file, _CharTokenizer(), dev_math_per_outcome=3)
    assert [row["id"] for row in again] == [row["id"] for row in rows]
    off_dir, off_requests = _run_dir(tmp_path / "off", prompt_tokens_off=True)
    with pytest.raises(ValueError, match="not what the server saw"):
        report_module.build_set_b(off_dir, off_requests, _CharTokenizer(), dev_math_per_outcome=3)


def test_write_rows_counts_scored_tokens_per_set_and_group(tmp_path):
    rows = [
        {"id": "a", "set": "A", "group": "math", "input_ids": list(range(10)), "spans": [[4, 10]]},
        {"id": "b", "set": "B", "group": "dev_math/passed", "input_ids": list(range(8)), "spans": [[2, 4], [5, 8]]},
    ]
    manifest = report_module.write_rows(rows, tmp_path / "rows.jsonl")
    assert manifest["scored_tokens"] == {"A": 6, "B": 5} and manifest["longest_row_tokens"] == 10
    assert manifest["groups"]["B:dev_math/passed"] == {"rows": 1, "scored_tokens": 5, "tokens": 8}
    assert json.loads((tmp_path / "rows.manifest.json").read_text(encoding="utf-8")) == manifest
    assert scorer.read_rows(tmp_path / "rows.jsonl") == rows


def test_average_ranks_and_correlations_match_hand_arithmetic():
    ranks = report_module.average_ranks(torch.tensor([10.0, 20.0, 20.0, 5.0, 20.0]))
    assert ranks.tolist() == [2.0, 4.0, 4.0, 1.0, 4.0]
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert report_module.pearson(x, 3 * x + 1) == pytest.approx(1.0)
    assert report_module.pearson(x, torch.tensor([4.0, 1.0, 3.0, 2.0])) == pytest.approx(-0.4)
    assert report_module.spearman(x, x.exp()) == pytest.approx(1.0)  # monotone, far from linear
    assert report_module.pearson(x, x.exp()) < 0.95
    assert report_module.spearman(x, -x) == pytest.approx(-1.0)
    assert report_module.pearson(x, torch.ones(4)) is None and report_module.pearson(x[:1], x[:1]) is None
    # With ties: ranks [1, 2.5, 2.5, 4] against [1, 2, 3, 4].
    tied = report_module.spearman(torch.tensor([1.0, 2.0, 2.0, 3.0]), x)
    assert tied == pytest.approx(4.5 / math.sqrt(4.5 * 5.0))


def test_spearman_agrees_with_scipy_on_tied_data():
    stats = pytest.importorskip("scipy.stats")
    generator = torch.Generator().manual_seed(5)
    x = torch.randint(0, 12, (500,), generator=generator).to(torch.float32)
    y = x + torch.randint(0, 9, (500,), generator=generator)
    assert report_module.spearman(x, y) == pytest.approx(stats.spearmanr(x.numpy(), y.numpy()).statistic, abs=1e-9)
    assert report_module.pearson(x, y) == pytest.approx(stats.pearsonr(x.numpy(), y.numpy()).statistic, abs=1e-9)


def test_summarize_gives_the_quantiles_mean_and_standard_deviation():
    summary = report_module.summarize(torch.arange(101, dtype=torch.float32))
    assert summary["mean"] == pytest.approx(50.0) and summary["std"] == pytest.approx(math.sqrt(858.5))
    assert [summary[key] for key in ("p10", "p25", "p50", "p75", "p90", "p95", "p99")] == pytest.approx(
        [10, 25, 50, 75, 90, 95, 99]
    )


def _fields(per_row: list[dict]) -> dict[str, torch.Tensor]:
    """Scorer fields for rows of constant values: ``{"n", "d", "s", "kl", "u16", ...}`` per row."""
    out = {key: [] for key in (*scorer.FLOAT_FIELDS, *scorer.INT_FIELDS, "row", "position", "token")}
    for index, row in enumerate(per_row):
        for position in range(row["n"]):
            values = {
                "kl_teacher_master": row.get("d", 0.1), "js_master_student": row.get("s", 0.05),
                "kl_teacher_student": row.get("kl", 0.3), "js_teacher_student": 0.07,
                "teacher_mass_top16": row.get("u16", 0.9), "teacher_mass_top32": 0.95,
                "argmax_master": 1, "argmax_student": 1 + int(row.get("differ", False)), "argmax_teacher": 1,
                "rank_student_token": row.get("rank", 0), "row": index, "position": position, "token": 7,
            }  # fmt: skip
            if "s_by_position" in row:
                values["js_master_student"] = row["s_by_position"][position]
            if "u16_by_position" in row:
                values["teacher_mass_top16"] = row["u16_by_position"][position]
            for key in out:
                out[key].append(values.get(key, 0.0 if key in scorer.FLOAT_FIELDS else 0))
    return {
        key: torch.tensor(values, dtype=torch.float32 if key in scorer.FLOAT_FIELDS else torch.int32)
        for key, values in out.items()
    }


def test_derive_gives_the_excess_and_the_relative_position():
    fields = _fields([{"n": 4, "d": 0.1, "kl": 0.3}, {"n": 2, "d": 0.5, "kl": 0.2, "differ": True, "rank": 70}])
    derived = report_module.derive(fields)
    assert derived["e"].tolist() == pytest.approx([0.2] * 4 + [0.0] * 2)  # never negative
    assert derived["relative_position"].tolist() == pytest.approx([0, 0.25, 0.5, 0.75, 0, 0.5])
    assert derived["master_student_argmax_differ"].tolist() == [0.0] * 4 + [1.0] * 2
    assert derived["token_in_student_top_k"].tolist() == [1.0] * 4 + [0.0] * 2


def test_support_overlap_table_cuts_at_the_sets_quantiles():
    s = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]
    u = [0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.1, 0.6]
    fields = _fields([{"n": 8, "s_by_position": s, "u16_by_position": u}])
    derived = report_module.derive(fields)
    mask = torch.ones(8, dtype=torch.bool)
    late = derived["position"] >= 4
    table = report_module.support_overlap_table(derived, mask, {"s": 0.75, "u16": 0.50}, {"late": late})
    assert table["s_cutoff"] == pytest.approx(0.0625) and table["u16_cutoff"] == pytest.approx(0.5)
    cells = table["cells"]
    # s is high for the last two positions (u 0.1 and 0.6); u is low for 0.2, 0.3, 0.4, 0.1.
    assert {name: cell["positions"] for name, cell in cells.items()} == {
        "high_s/low_u16": 1, "high_s/high_u16": 1, "low_s/low_u16": 3, "low_s/high_u16": 3,
    }  # fmt: skip
    assert sum(cell["share"] for cell in cells.values()) == pytest.approx(1.0)
    assert cells["high_s/low_u16"]["mean_s"] == pytest.approx(0.07)
    assert cells["low_s/low_u16"]["mean_s"] == pytest.approx((0.02 + 0.04 + 0.06) / 3)
    assert cells["high_s/low_u16"]["share_within"]["late"] == pytest.approx(1 / 4)
    assert cells["low_s/high_u16"]["share_within"]["late"] == pytest.approx(1 / 4)


def _rows_and_fields():
    rows = [
        {"id": "a0", "set": "A", "group": "math", "spans": [[1, 41]]},
        {"id": "a1", "set": "A", "group": "tool_calling", "spans": [[1, 21]]},
        *[
            {"id": f"b{i}", "set": "B", "group": f"dev_math/{'passed' if i < 5 else 'failed'}", "suite": "dev_math",
             "passed": i < 5, "spans": [[1, 31]]}
            for i in range(10)
        ],
    ]  # fmt: skip
    ramp = [0.001 * (index + 1) for index in range(30)]
    per_row = [{"n": 40, "s": 0.01, "d": 0.2, "kl": 0.25}, {"n": 20, "s": 0.03, "d": 0.1, "kl": 0.4}]
    per_row += [
        {"n": 30, "s_by_position": [value * (1 if i < 5 else 6) + 0.0001 * i for value in ramp], "d": 0.3, "kl": 0.9,
         "differ": i >= 5}
        for i in range(10)
    ]  # fmt: skip
    return rows, _fields(per_row)


def test_build_report_never_pools_the_two_sets():
    rows, fields = _rows_and_fields()
    report = report_module.build_report(rows, fields, {"transformers": "x"})
    assert report["units"] == "nats" and report["scorer"] == {"transformers": "x"}
    a, b = report["sets"]["A"], report["sets"]["B"]
    assert (a["rows"], a["positions"], b["rows"], b["positions"]) == (2, 60, 10, 300)
    assert a["groups"]["all"]["summary"]["s"]["mean"] == pytest.approx((40 * 0.01 + 20 * 0.03) / 60)
    assert a["groups"]["math"]["summary"]["d"]["p50"] == pytest.approx(0.2)
    assert a["groups"]["tool_calling"]["summary"]["e"]["mean"] == pytest.approx(0.3)
    assert set(a["groups"]) == {"all", "math", "tool_calling"} and "passed_against_failed" not in a
    assert set(b["groups"]) == {"all", "dev_math/passed", "dev_math/failed", "passed", "failed"}
    assert b["groups"]["failed"]["rates"]["master_student_argmax_differ"] == 1.0
    assert b["groups"]["passed"]["rates"]["master_student_argmax_differ"] == 0.0
    assert b["groups"]["all"]["share_of_positions_with_s_above"]["0.01"] > 0.5
    # s rises with the position inside every Set B trace: a rank correlation near one within a trace group.
    assert b["groups"]["passed"]["correlations_of_s"]["position"]["spearman"] > 0.95
    assert a["groups"]["math"]["correlations_of_s"]["position"]["pearson"] is None  # s is constant there
    assert a["support_overlap"]["primary"]["s_cutoff"] != b["support_overlap"]["primary"]["s_cutoff"]


def test_build_report_compares_failed_with_passed_traces_on_set_b():
    rows, fields = _rows_and_fields()
    block = report_module.build_report(rows, fields)["sets"]["B"]["passed_against_failed"]
    scope = block["by_scope"]["dev_math"]
    assert (scope["passed_traces"], scope["failed_traces"]) == (5, 5) and len(block["traces"]) == 10
    difference = scope["measures"]["mean_s"]["failed_minus_passed"]
    assert difference["difference"] == pytest.approx(scope["measures"]["mean_s"]["failed_mean"]
                                                     - scope["measures"]["mean_s"]["passed_mean"])
    assert difference["ci95"][0] > 0 and difference["n"] == [5, 5]
    shares = [scope["measures"][f"share_{cell}"] for cell in ("high_s_low_u16", "high_s_high_u16", "low_s_low_u16",
                                                               "low_s_high_u16")]  # fmt: skip
    assert sum(share["failed_mean"] for share in shares) == pytest.approx(1.0)
    # The top quartile of s lies in the failed traces, whose s is six times the passed ones'.
    high = scope["measures"]["share_high_s_high_u16"]
    assert high["passed_mean"] == 0.0 and high["failed_mean"] == pytest.approx(0.5, abs=0.05)
    assert block["by_scope"]["all"]["measures"]["mean_d"]["failed_minus_passed"]["difference"] == pytest.approx(0.0)


def test_build_report_refuses_positions_of_other_rows():
    rows, fields = _rows_and_fields()
    with pytest.raises(ValueError, match="not the scored positions"):
        report_module.build_report(rows[:-1], fields)
    rows[0]["spans"] = [[1, 40]]
    with pytest.raises(ValueError, match="not the scored positions"):
        report_module.build_report(rows, fields)


def test_the_report_command_writes_the_json_and_prints_the_tables(tmp_path, capsys):
    rows, fields = _rows_and_fields()
    rows_file, positions = tmp_path / "rows.jsonl", tmp_path / "positions.pt"
    rows_file.write_text("".join(json.dumps({**row, "input_ids": [0] * 50}) + "\n" for row in rows), "utf-8")
    torch.save(fields, positions)
    out = tmp_path / "report.json"
    code = report_module.main(["report", "--rows", str(rows_file), "--positions", str(positions), "--out", str(out)])
    assert code == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["sets"]["B"]["positions"] == 300 and saved["definitions"]["s"] == "JS(pM, pQ)"
    printed = capsys.readouterr().out
    assert "**Set A: 2 rows, 60 positions**" in printed and "high_s/low_u16" in printed
    assert "Pearson / Spearman" in printed
