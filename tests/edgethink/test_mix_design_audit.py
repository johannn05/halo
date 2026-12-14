"""CPU tests of the mix design audit: quantiles and budgets against hand arithmetic, solutions per problem, which
rows a duplicate-free draw may take, the seeded draw and its shares, optimizer steps, and a made-up mix end to end."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import finalize_training_mix as training_mix  # noqa: E402
import mix_design_audit as audit  # noqa: E402
import token_balanced_mix as mixer  # noqa: E402


def _row(row_id: str, prompt: str, *, answer: str = "an answer", tools=None, thinking: bool = True, meta=None):
    messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    return {"id": row_id, "messages": messages, "thinking": thinking, "tools": tools, "source": "made up",
            "meta": meta or {}}  # fmt: skip


def _record(row_id: str, category: str, tokens: int, *, key=None, rendered=None, thinking=True, correct=None):
    return {
        "id": row_id, "category": category, "prompt_key": key or row_id, "supervised_tokens": tokens,
        "rendered_tokens": tokens + 10 if rendered is None else rendered, "thinking": thinking,
        "teacher_correct": correct,
    }  # fmt: skip


def _write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _uniform(category: str, count: int, tokens: int) -> list[dict]:
    return [_record(f"{category}/{index:03d}/on", category, tokens) for index in range(count)]


def _eligible() -> dict[str, list[dict]]:
    """General QA binds: 2,200 tokens at 22% allow 10,000 in all, the other three allow more."""
    return {
        "math": [_record(f"train_math/{index}/s0", "math", 100) for index in range(100)],
        "general_qa": _uniform("general_qa", 22, 100),
        "instruction_following": _uniform("instruction_following", 30, 50),
        "tool_calling": _uniform("tool_calling", 50, 25),
    }


# ---------------------------------------------------------------------------
# Quantiles, budgets, ids and prompt keys
# ---------------------------------------------------------------------------


def test_quantile_interpolates_linearly_between_order_statistics():
    values = [5, 1, 3, 2, 4]
    assert audit.quantile(values, 0.10) == pytest.approx(1.4)
    assert audit.quantile(values, 0.25) == pytest.approx(2.0)
    assert audit.quantile(values, 0.50) == pytest.approx(3.0)
    assert audit.quantile(values, 0.90) == pytest.approx(4.6)
    assert audit.quantile(values, 0.0) == 1 and audit.quantile(values, 1.0) == 5
    assert audit.quantile([1, 2], 0.25) == pytest.approx(1.25)
    assert audit.quantile([7], 0.9) == 7
    with pytest.raises(ValueError):
        audit.quantile([], 0.5)
    with pytest.raises(ValueError):
        audit.quantile([1, 2], 1.5)


def test_length_distribution_counts_a_row_at_its_budget_and_not_one_token_over():
    distribution = audit.length_distribution([100, 1024, 1025, 1536, 2048, 2049])
    assert distribution["at_most"] == {"1024": 2, "1536": 4, "2048": 5}
    assert (distribution["count"], distribution["min"], distribution["max"]) == (6, 100, 2049)
    assert distribution["p50"] == pytest.approx((1025 + 1536) / 2)
    assert distribution["mean"] == pytest.approx(7782 / 6)
    assert distribution["total"] == 7782
    assert audit.length_distribution([]) == {"count": 0}


def test_base_id_and_math_problem():
    assert audit.base_id("tool_calling/a/on#2") == "tool_calling/a/on"
    assert audit.base_id("tool_calling/a#b/on") == "tool_calling/a#b/on"
    assert audit.math_problem("train_math_v4/34723/s0") == "train_math_v4/34723"
    assert audit.math_problem("train_math/7/s1#2") == "train_math/7"
    assert audit.math_problem("train_math/7/s0") != audit.math_problem("train_math_v4/7/s0")


def test_prompt_key_ignores_case_whitespace_and_the_answer_and_reads_the_tools():
    tools = [{"function": {"name": "f", "parameters": {}}}]
    first = audit.prompt_key(_row("a", "What  is\nTHIS?", answer="one", tools=tools))
    assert first == audit.prompt_key(_row("b", "what is this?", answer="two", tools=tools))
    assert first != audit.prompt_key(_row("c", "what is this?", tools=[{"function": {"name": "g"}}]))
    assert first != audit.prompt_key(_row("d", "what is this?"))
    assert first != audit.prompt_key(_row("e", "what is that?", tools=tools))
    with pytest.raises(ValueError, match="no assistant turn"):
        audit.prompt_key({"id": "f", "messages": [{"role": "user", "content": "hello"}]})


def test_held_out_keys_read_halo_rows_and_ignore_the_thinking_switch():
    stored = [
        training_mix.to_halo_row(_row("general_qa/h/off", "A held-out question", thinking=False)),
        training_mix.to_halo_row(_row("train_math/5/s0", "A held-out problem")),
    ]
    assert json.loads(stored[0]["messages"])[0]["role"] == "system"  # the switch is stored in front of the row
    keys = audit.held_out_keys(stored)
    assert keys["ids"] == {"general_qa/h/off", "train_math/5/s0"}
    assert keys["problems"] == {"train_math/5"}
    assert audit.prompt_key(_row("other", "a held-out  QUESTION", thinking=True)) in keys["prompts"]
    assert audit.prompt_key(_row("other", "another question")) not in keys["prompts"]


# ---------------------------------------------------------------------------
# Solutions per problem
# ---------------------------------------------------------------------------


def test_solutions_per_problem_counts_samples_and_repeated_prompts():
    records = [
        {"id": "train_math/1/s0", "prompt": "Find x."},
        {"id": "train_math/1/s1", "prompt": "Find x."},
        {"id": "train_math_v4/2/s0", "prompt": "find   X."},
        {"id": "train_math/3/s0", "prompt": "Find y."},
    ]
    counted = audit.solutions_per_problem(records)
    assert (counted["rows"], counted["problems"]) == (4, 3)
    assert counted["problems_with_several_rows"] == 1 and counted["most_rows_of_one_problem"] == 2
    assert counted["rows_by_sample_label"] == {"s0": 3, "s1": 1}
    assert counted["prompts_repeated_exactly"] == 1
    assert counted["prompts_repeated_after_normalization"] == 1

    single = audit.solutions_per_problem(records[2:])
    assert single["problems_with_several_rows"] == 0 and single["most_rows_of_one_problem"] == 1
    assert single["prompts_repeated_exactly"] == 0 and single["prompts_repeated_after_normalization"] == 0
    only_normalized = audit.solutions_per_problem([records[0], records[2]])
    assert only_normalized["prompts_repeated_exactly"] == 0
    assert only_normalized["prompts_repeated_after_normalization"] == 1


def test_pool_usage_separates_trained_held_out_and_spare_rows():
    pool = [
        _row("train_math/1/s0", "one", meta={"teacher_correct": True}),
        _row("train_math/2/s0", "two", meta={"teacher_correct": False}),
        _row("train_math/3/s0", "three", meta={"teacher_correct": True}),
        _row("train_math/4/s0", "four", meta={"teacher_correct": False}),
        _row("train_math/5/s0", "five", meta={"teacher_correct": True}),
    ]
    usage = audit.pool_usage(pool, {"train_math/1/s0", "train_math/2/s0"}, {"train_math/3/s0"})
    assert (usage["rows"], usage["problems"], usage["most_rows_of_one_problem"]) == (5, 5, 1)
    assert usage["rows_in_the_training_rows"] == 2 and usage["rows_held_out"] == 1
    assert usage["rows_in_neither"] == 2 and usage["rows_in_neither_teacher_correct"] == 1


# ---------------------------------------------------------------------------
# Which rows a duplicate-free draw may take
# ---------------------------------------------------------------------------


def test_eligible_rows_refuse_long_rows_held_out_rows_copies_and_repeated_prompts():
    records = [
        _record("train_math/1/s0", "math", 100, rendered=8193),
        _record("train_math/2/s0", "math", 100, rendered=8192),
        _record("train_math/2/s1", "math", 100, key="another wording of problem 2"),
        _record("train_math/3/s0", "math", 100),
        _record("tool_calling/a/on", "tool_calling", 10, key="ask a"),
        _record("tool_calling/a/on#2", "tool_calling", 10, key="ask a"),
        _record("tool_calling/b/on#2", "tool_calling", 10, key="ask b"),
        _record("tool_calling/c/on", "tool_calling", 10, key="ask a"),
        _record("general_qa/h/on", "general_qa", 10),
        _record("general_qa/h/on#2", "general_qa", 10),
        _record("general_qa/p/off", "general_qa", 10, key="a held-out prompt"),
        _record("general_qa/q/off", "general_qa", 10),
        _record("instruction_following/x/off", "instruction_following", 10),
    ]
    held = {"ids": {"general_qa/h/on"}, "prompts": {"a held-out prompt"}, "problems": {"train_math/3"}}
    eligible, refused = audit.eligible_rows(list(reversed(records)), held, max_length=8192)
    assert {category: [row["id"] for row in rows] for category, rows in eligible.items()} == {
        "math": ["train_math/2/s0"],
        "instruction_following": ["instruction_following/x/off"],
        "general_qa": ["general_qa/q/off"],
        "tool_calling": ["tool_calling/a/on", "tool_calling/b/on#2"],
    }
    assert refused["math"] == {"over_max_length": 1, "held_out": 1, "repeated_copy": 0, "repeated_prompt": 1}
    assert refused["tool_calling"] == {"over_max_length": 0, "held_out": 0, "repeated_copy": 1, "repeated_prompt": 1}
    assert refused["general_qa"] == {"over_max_length": 0, "held_out": 3, "repeated_copy": 0, "repeated_prompt": 0}
    assert sum(refused["instruction_following"].values()) == 0
    assert sum(len(rows) for rows in eligible.values()) + sum(sum(r.values()) for r in refused.values()) == 13


# ---------------------------------------------------------------------------
# The draw
# ---------------------------------------------------------------------------


def test_draw_mix_finds_the_binding_category_and_hits_every_share():
    draw = audit.draw_mix(_eligible(), audit.PILOT_SHARES, seed=7)
    assert draw["binding_category"] == "general_qa"
    assert draw["largest_feasible_supervised_tokens"] == pytest.approx(10_000)
    categories = draw["categories"]
    assert {name: entry["rows"] for name, entry in categories.items()} == {
        "math": 55, "instruction_following": 26, "general_qa": 22, "tool_calling": 40,
    }  # fmt: skip
    assert {name: entry["supervised_tokens"] for name, entry in categories.items()} == {
        "math": 5_500, "instruction_following": 1_300, "general_qa": 2_200, "tool_calling": 1_000,
    }  # fmt: skip
    assert (draw["rows"], draw["supervised_tokens"]) == (143, 10_000)
    for name, share in audit.PILOT_SHARES.items():
        assert categories[name]["share_of_supervised_tokens"] == pytest.approx(share)
    assert draw["largest_share_error"] == pytest.approx(0.0, abs=1e-12)
    assert categories["math"]["largest_total_this_category_allows"] == pytest.approx(10_000 / 0.55)
    assert categories["tool_calling"]["rendered_tokens"] == 40 * 35


def test_draw_mix_is_seeded_takes_no_row_twice_and_only_eligible_rows():
    eligible = _eligible()
    first = audit.draw_mix(eligible, audit.PILOT_SHARES, seed=7)
    assert audit.draw_mix(eligible, audit.PILOT_SHARES, seed=7)["ids"] == first["ids"]
    shuffled = {category: list(reversed(rows)) for category, rows in eligible.items()}
    assert audit.draw_mix(shuffled, audit.PILOT_SHARES, seed=7)["ids"] == first["ids"]
    assert audit.draw_mix(eligible, audit.PILOT_SHARES, seed=8)["ids"]["math"] != first["ids"]["math"]
    for category, ids in first["ids"].items():
        assert len(set(ids)) == len(ids)
        assert set(ids) <= {row["id"] for row in eligible[category]}
    assert set(first["ids"]["general_qa"]) == {row["id"] for row in eligible["general_qa"]}


def test_draw_mix_at_a_smaller_total_and_what_it_refuses():
    eligible = _eligible()
    draw = audit.draw_mix(eligible, audit.PILOT_SHARES, seed=7, total_tokens=5_000)
    assert {name: entry["rows"] for name, entry in draw["categories"].items()} == {
        "math": 27, "instruction_following": 13, "general_qa": 11, "tool_calling": 20,
    }  # fmt: skip
    assert draw["supervised_tokens"] == 2_700 + 650 + 1_100 + 500
    assert draw["categories"]["math"]["share_of_supervised_tokens"] == pytest.approx(2_700 / 4_950)
    assert draw["largest_share_error"] == pytest.approx(0.55 - 2_700 / 4_950)
    assert draw["binding_category"] == "general_qa" and draw["target_supervised_tokens"] == 5_000
    with pytest.raises(ValueError, match="more than general_qa can supply"):
        audit.draw_mix(eligible, audit.PILOT_SHARES, seed=7, total_tokens=20_000)
    with pytest.raises(ValueError, match="outside"):
        audit.draw_mix(eligible, audit.PILOT_SHARES, seed=7, total_tokens=5_000, tolerance=1e-6)
    with pytest.raises(ValueError, match="no eligible supervised token"):
        audit.draw_mix({**eligible, "tool_calling": []}, audit.PILOT_SHARES, seed=7)
    with pytest.raises(ValueError, match="sum to 1"):
        audit.draw_mix(eligible, {**audit.PILOT_SHARES, "math": 0.5}, seed=7)
    with pytest.raises(ValueError, match="sum to 1"):
        audit.draw_mix(eligible, {"math": 1.0}, seed=7)


@pytest.mark.parametrize("seed", range(6))
def test_draw_mix_passes_over_a_row_that_would_overshoot_and_keeps_filling(seed):
    eligible = {
        "math": [_record("train_math/0/s0", "math", 300)]
        + [_record(f"train_math/{index}/s0", "math", 100) for index in range(1, 6)],
        "general_qa": _uniform("general_qa", 500, 1),
        "instruction_following": _uniform("instruction_following", 500, 1),
        "tool_calling": _uniform("tool_calling", 500, 1),
    }
    draw = audit.draw_mix(eligible, audit.PILOT_SHARES, seed=seed, total_tokens=909)
    assert draw["categories"]["math"]["supervised_tokens"] == 500
    assert draw["categories"]["general_qa"]["rows"] == 200
    assert draw["categories"]["instruction_following"]["rows"] == 118
    assert draw["categories"]["tool_calling"]["rows"] == 91
    assert draw["supervised_tokens"] == 909


def test_draw_reports_the_drawn_math_rows():
    eligible = _eligible()
    eligible["math"] = [
        _record(f"train_math/{index}/s0", "math", 100, correct=index % 4 == 0) for index in range(100)
    ]
    draw = audit.draw_mix(eligible, audit.PILOT_SHARES, seed=3)
    drawn = {row["id"]: row for row in eligible["math"] if row["id"] in set(draw["ids"]["math"])}
    assert draw["math_rows_teacher_correct"] == sum(row["teacher_correct"] for row in drawn.values())
    assert draw["math_supervised_tokens"]["count"] == 55
    assert draw["math_supervised_tokens"]["at_most"] == {"1024": 55, "1536": 55, "2048": 55}


# ---------------------------------------------------------------------------
# Optimizer steps and the recipe
# ---------------------------------------------------------------------------


def test_optimizer_steps_reproduce_the_runs_on_the_mix():
    assert audit.optimizer_steps(16_424 - 17, 4, 2) == 2_051  # Run C
    assert audit.optimizer_steps(16_424 - 17, 8, 1) == 2_051  # Run A
    assert audit.optimizer_steps(16_424, 4, 2) == 2_053
    assert audit.optimizer_steps(9, 4, 2) == 2  # three micro-batches, the last step holds one
    assert audit.optimizer_steps(8, 4, 2) == 1
    assert audit.optimizer_steps(1, 4, 2) == 1
    assert audit.optimizer_steps(17, 4, 1) == 5


def test_read_batch_settings_of_the_run_c_recipe_and_of_a_recipe_without_them(tmp_path):
    assert audit.read_batch_settings(audit.RECIPE) == {
        "max_length": 8192, "per_device_train_batch_size": 4, "gradient_accumulation_steps": 2,
    }  # fmt: skip
    short = tmp_path / "recipe.yaml"
    short.write_text("max_length: 4096\nper_device_train_batch_size: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        audit.read_batch_settings(short)


# ---------------------------------------------------------------------------
# A made-up mix, end to end
# ---------------------------------------------------------------------------

_TOKENS = {"math": 55, "general_qa": 22, "instruction_following": 13, "tool_calling": 10}
_COUNTS = {"math": 40, "general_qa": 20, "instruction_following": 30, "tool_calling": 30}


def _made_up_mix(directory: Path) -> dict[str, Path]:
    """A mix where general QA binds at 2,000 tokens: 20 rows of every category are then drawn.

    Beside the uniform rows it holds a math row over the trainer's length, ten repeated tool rows, one held-out row
    per category (in ``mix_rows.jsonl`` and ``heldout.jsonl`` only) and a training row that asks a held-out prompt.
    """
    selected, statistics, held = [], [], []

    def add(row, category, tokens, *, rendered=None, training=True):
        selected.append(row)
        if training:
            statistics.append({
                "id": row["id"], "category": category, "supervised_tokens": tokens,
                "rendered_tokens": tokens + 20 if rendered is None else rendered, "thinking": row["thinking"],
                "tool_calls": 0,
            })  # fmt: skip
        else:
            held.append(training_mix.to_halo_row(row))

    for index in range(_COUNTS["math"]):
        prefix = "train_math" if index % 2 else "train_math_v4"
        meta = {"teacher_correct": index % 2 == 0, "num_tokens": _TOKENS["math"] - 1}
        add(_row(f"{prefix}/{index}/s0", f"Problem number {index}", meta=meta), "math", _TOKENS["math"])
    long_meta = {"teacher_correct": True, "num_tokens": 8_100}
    add(_row("train_math/900/s0", "A very long problem", meta=long_meta), "math", 8_101, rendered=9_000)
    for category in ("general_qa", "instruction_following"):
        for index in range(_COUNTS[category]):
            row = _row(f"{category}/{index:03d}/off", f"{category} prompt {index}", thinking=index % 2 == 0)
            add(row, category, _TOKENS[category])
    tools = [{"function": {"name": "lookup", "parameters": {"properties": {}}}}]
    for index in range(_COUNTS["tool_calling"]):
        row = _row(f"tool_calling/{index:03d}/on", f"Tool request {index}", tools=tools)
        add(row, "tool_calling", _TOKENS["tool_calling"])
        if index < 10:
            add({**row, "id": row["id"] + "#2", "repeat_of": row["id"]}, "tool_calling", _TOKENS["tool_calling"])
    add(_row("train_math/901/s0", "A held-out problem"), "math", 55, training=False)
    add(_row("general_qa/held/off", "A held-out question", thinking=False), "general_qa", 22, training=False)
    add(_row("instruction_following/held/on", "A held-out instruction"), "instruction_following", 13, training=False)
    add(_row("tool_calling/held/on", "A held-out tool request", tools=tools), "tool_calling", 10, training=False)
    add(_row("general_qa/leak/on", "a held-out   QUESTION"), "general_qa", 22)

    directory.mkdir(parents=True, exist_ok=True)
    training_ids = {row["id"] for row in statistics}
    _write_jsonl(directory / "mix_rows.jsonl", selected)
    _write_jsonl(directory / "row_stats.jsonl", statistics)
    _write_jsonl(directory / "heldout.jsonl", held)
    _write_jsonl(
        directory / "mix.jsonl", [training_mix.to_halo_row(row) for row in selected if row["id"] in training_ids]
    )
    math_rows = [row for row in selected if row["id"].startswith("train_math")]
    spare = [
        _row("train_math/950/s0", "A spare problem", meta={"teacher_correct": True}),
        _row("train_math_v4/951/s0", "Another spare problem", meta={"teacher_correct": False}),
    ]
    _write_jsonl(directory / "pool.jsonl", math_rows + spare)
    requests = [{"id": row["id"], "messages": row["messages"][:1]} for row in math_rows + spare]
    requests += [
        {"id": "fixture/1/s0", "messages": [{"role": "user", "content": "a fixture"}]},
        {"id": "general_qa/000/off", "messages": [{"role": "user", "content": "general_qa prompt 0"}]},
        {"id": "train_math/952/s0", "messages": [{"role": "user", "content": "A problem cut at the token limit"}]},
    ]
    _write_jsonl(directory / "requests.jsonl", requests)
    return {"pool": directory / "pool.jsonl", "requests": directory / "requests.jsonl"}


def test_build_audit_of_a_made_up_mix(tmp_path):
    files = _made_up_mix(tmp_path / "mix")
    report = audit.build_audit(tmp_path / "mix", math_pool=files["pool"], math_requests=[files["requests"]], seed=11)
    json.dumps(report)

    assert report["training_rows"]["rows"] == 40 + 1 + 20 + 30 + 30 + 10 + 1
    assert report["training_rows"]["rows_the_trainer_keeps"] == 131
    assert report["training_rows"]["optimizer_steps_one_epoch"] == 17  # 33 micro-batches of four, two a step
    solutions = report["math_solutions"]
    assert (solutions["training_rows"]["rows"], solutions["training_rows"]["problems"]) == (41, 41)
    assert solutions["training_rows"]["most_rows_of_one_problem"] == 1
    assert solutions["training_rows"]["teacher_correct"] == {"False": 20, "True": 21}
    assert solutions["pool"]["rows"] == 44 and solutions["pool"]["rows_held_out"] == 1
    assert solutions["pool"]["rows_in_neither"] == 2 and solutions["pool"]["rows_in_neither_teacher_correct"] == 1
    assert solutions["generation_requests"]["rows"] == 45  # the pool's 44 and the one cut at the token limit

    lengths = report["math_lengths"]
    assert lengths["rows_over_max_length"] == 1
    assert lengths["supervised_tokens"]["all"]["count"] == 41
    assert lengths["supervised_tokens"]["all"]["at_most"] == {"1024": 40, "1536": 40, "2048": 40}
    assert lengths["supervised_tokens"]["teacher_correct"]["count"] == 21
    assert lengths["supervised_tokens"]["teacher_incorrect"]["max"] == 55
    assert lengths["completion_tokens"]["all"]["min"] == 54

    held = report["held_out"]
    assert held["rows"] == 4 and held["ids_among_the_training_rows"] == 0
    assert held["prompts_among_the_training_rows"] == 1 and held["math_problems_among_the_training_rows"] == 0
    candidates = report["candidates"]
    assert candidates["math"]["refused"]["over_max_length"] == 1 and candidates["math"]["eligible_rows"] == 40
    assert candidates["general_qa"]["refused"]["held_out"] == 1 and candidates["general_qa"]["eligible_rows"] == 20
    assert candidates["tool_calling"]["refused"]["repeated_copy"] == 10
    assert candidates["tool_calling"]["eligible_supervised_tokens"] == 300

    primary = report["draws"]["primary"]
    assert primary["binding_category"] == "general_qa"
    drawn_rows = {name: entry["rows"] for name, entry in primary["categories"].items()}
    assert drawn_rows == dict.fromkeys(mixer.CATEGORIES, 20)
    assert (primary["rows"], primary["supervised_tokens"], primary["optimizer_steps_one_epoch"]) == (80, 2_000, 10)
    assert primary["categories"]["general_qa"]["rows_thinking_off"] == 10
    drawn = [row_id for ids in primary["ids"].values() for row_id in ids]
    assert len(set(drawn)) == 80 and not any("#" in row_id for row_id in drawn)
    assert "general_qa/leak/on" not in drawn and "train_math/900/s0" not in drawn
    assert not {"train_math/901/s0", "general_qa/held/off", "tool_calling/held/on"} & set(drawn)

    correct = report["draws"]["math_teacher_correct"]
    assert correct["categories"]["math"]["eligible_rows"] == 20
    assert correct["categories"]["math"]["rows"] == 20 and correct["math_rows_teacher_correct"] == 20
    assert report["draws"]["math_at_most_2048"]["ids"] == primary["ids"]
    assert audit.build_audit(
        tmp_path / "mix", math_pool=files["pool"], math_requests=[files["requests"]], seed=11
    )["draws"]["primary"]["ids"] == primary["ids"]

    text = audit.markdown(report)
    assert text.isascii() and "Draw primary (seed 11): general_qa binds" in text
    assert "| math | 55% | 40 | 2,200 | 20 | 1,100 | 55.00% | 20 / 0 |" in text


def test_an_alternative_draw_that_cannot_be_made_is_reported_and_the_primary_one_raises(tmp_path):
    _made_up_mix(tmp_path / "mix")
    rows = [json.loads(line) for line in open(tmp_path / "mix" / "mix_rows.jsonl", encoding="utf-8")]
    for row in rows:
        row["meta"] = {**row["meta"], "teacher_correct": False} if row["id"].startswith("train_math") else row["meta"]
    _write_jsonl(tmp_path / "mix" / "mix_rows.jsonl", rows)
    report = audit.build_audit(tmp_path / "mix", math_pool=None, math_requests=())
    assert "pool" not in report["math_solutions"] and "generation_requests" not in report["math_solutions"]
    assert report["draws"]["primary"]["rows"] == 80
    assert "no eligible supervised token" in report["draws"]["math_teacher_correct"]["error"]
    assert "not possible" in audit.markdown(report)

    statistics = [json.loads(line) for line in open(tmp_path / "mix" / "row_stats.jsonl", encoding="utf-8")]
    _write_jsonl(
        tmp_path / "mix" / "row_stats.jsonl", [row for row in statistics if row["category"] != "tool_calling"]
    )
    with pytest.raises(ValueError, match="row_stats.jsonl has no row"):
        audit.build_audit(tmp_path / "mix", math_pool=None, math_requests=())


def test_main_writes_the_report_and_says_when_it_cannot(tmp_path, capsys):
    files = _made_up_mix(tmp_path / "mix")
    out = tmp_path / "out" / "audit.json"
    arguments = ["--mix-dir", str(tmp_path / "mix"), "--math-pool", str(files["pool"]), "--math-requests",
                 str(files["requests"]), "--out", str(out)]  # fmt: skip
    assert audit.main(arguments) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["draws"]["primary"]["seed"] == audit.SAMPLE_SEED and report["shares"] == audit.PILOT_SHARES
    assert capsys.readouterr().out.isascii()
    assert audit.main([*arguments, "--total-tokens", "900000"]) == 1
    assert "NOT audited" in capsys.readouterr().out


def test_the_shares_and_the_draws_are_what_the_audit_was_asked_for():
    assert audit.PILOT_SHARES == {
        "math": 0.55, "general_qa": 0.22, "instruction_following": 0.13, "tool_calling": 0.10,
    }  # fmt: skip
    assert set(audit.PILOT_SHARES) == set(mixer.CATEGORIES)
    assert audit.DRAWS["primary"] == (False, None)
    assert audit.LENGTH_BUDGETS == (1024, 1536, 2048)
