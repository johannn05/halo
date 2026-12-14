"""CPU tests of the teacher-correct mix: stratum shares, the thinking halves of a split category, what the
selection check refuses, and a made-up mix built end to end into a temporary directory."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import datasets
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import correct_math_mix as builder  # noqa: E402
import finalize_training_mix as training_mix  # noqa: E402
import mix_design_audit as audit  # noqa: E402

SPLIT = ("general_qa", "instruction_following")
# (category, thinking) -> (eligible rows, supervised tokens a row). Math binds at 55 teacher-correct rows of 100
# tokens: 10,000 tokens in all, and every stratum's target is a whole number of its rows.
STRATA = {
    ("general_qa", True): (15, 100),
    ("general_qa", False): (30, 50),
    ("instruction_following", True): (20, 50),
    ("instruction_following", False): (40, 25),
    ("tool_calling", True): (60, 25),
}
CORRECT_MATH_ROWS, WRONG_MATH_ROWS, MATH_TOKENS = 55, 30, 100
DRAWN = {"math": 55, "general_qa": 33, "instruction_following": 39, "tool_calling": 40}  # rows; 167 in all


def _prompt(row_id: str) -> str:
    return f"A made-up request, long enough to be looked for in an evaluation prompt: {row_id}"


def _row(row_id: str, *, thinking: bool = True, tools=None, meta=None) -> dict:
    messages = [{"role": "user", "content": _prompt(row_id)}, {"role": "assistant", "content": "an answer"}]
    return {"id": row_id, "messages": messages, "thinking": thinking, "tools": tools, "source": "made up",
            "meta": meta or {}}  # fmt: skip


def _record(row_id: str, category: str, tokens: int, *, thinking=True, correct=None, rendered=None, key=None):
    return {
        "id": row_id, "category": category, "prompt_key": key or row_id, "supervised_tokens": tokens,
        "rendered_tokens": tokens + 10 if rendered is None else rendered, "thinking": thinking,
        "teacher_correct": correct,
    }  # fmt: skip


def _eligible() -> dict[str, list[dict]]:
    eligible: dict[str, list[dict]] = {
        "math": [_record(f"train_math/{i}/s0", "math", MATH_TOKENS, correct=True) for i in range(CORRECT_MATH_ROWS)]
    }
    for (category, thinking), (count, tokens) in STRATA.items():
        mode = "on" if thinking else "off"
        eligible.setdefault(category, []).extend(
            _record(f"{category}/{index:03d}/{mode}", category, tokens, thinking=thinking) for index in range(count)
        )
    return eligible


def _write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _made_up_mix(directory: Path, *, correctness: bool = True) -> Path:
    """The strata above as a finalized mix, with rows no draw may take: math rows the grader refused, a correct
    math row over the trainer's length, a second solution of a held-out problem, and a repeated tool row."""
    selected, statistics, held = [], [], []

    def add(row, category, tokens, *, rendered=None, training=True):
        selected.append(row)
        if not training:
            held.append(training_mix.to_halo_row(row))
            return
        statistics.append({
            "id": row["id"], "category": category, "supervised_tokens": tokens, "thinking": row["thinking"],
            "rendered_tokens": tokens + 20 if rendered is None else rendered, "tool_calls": 0,
        })  # fmt: skip

    def verdict(value: bool) -> dict:
        return {"teacher_correct": value, "num_tokens": MATH_TOKENS} if correctness else {"num_tokens": MATH_TOKENS}

    for index in range(CORRECT_MATH_ROWS):
        add(_row(f"train_math/{index}/s0", meta=verdict(True)), "math", MATH_TOKENS)
    for index in range(WRONG_MATH_ROWS):
        add(_row(f"train_math_v4/{index}/s0", meta=verdict(False)), "math", MATH_TOKENS)
    add(_row("train_math/900/s0", meta=verdict(True)), "math", 8_101, rendered=9_000)
    add(_row("train_math/901/s1", meta=verdict(True)), "math", MATH_TOKENS)
    tools = [{"function": {"name": "lookup", "parameters": {"properties": {}}}}]
    for (category, thinking), (count, tokens) in STRATA.items():
        for index in range(count):
            mode = "on" if thinking else "off"
            own_tools = tools if category == "tool_calling" else None
            row = _row(f"{category}/{index:03d}/{mode}", thinking=thinking, tools=own_tools)
            add(row, category, tokens)
    repeated = _row("tool_calling/000/on", tools=tools)
    add({**repeated, "id": "tool_calling/000/on#2"}, "tool_calling", 25)
    add(_row("train_math/901/s0", meta=verdict(True)), "math", MATH_TOKENS, training=False)
    add(_row("general_qa/held/off", thinking=False), "general_qa", 50, training=False)

    directory.mkdir(parents=True, exist_ok=True)
    training_ids = {row["id"] for row in statistics}
    _write_jsonl(directory / "mix_rows.jsonl", selected)
    _write_jsonl(directory / "row_stats.jsonl", statistics)
    training_mix.write_jsonl(directory / "heldout.jsonl", held)
    _write_jsonl(
        directory / "mix.jsonl", [training_mix.to_halo_row(row) for row in selected if row["id"] in training_ids]
    )
    _write_jsonl(directory / "requests.jsonl", [{"id": "dev/1", "prompt": "<bos>An evaluation prompt of its own."}])
    return directory


def _digests(directory: Path) -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(directory.iterdir())}


# ---------------------------------------------------------------------------
# Strata
# ---------------------------------------------------------------------------


def test_a_split_category_gives_each_thinking_mode_half_its_share():
    shares = builder.resolve_stratum_shares(builder.SHARES, SPLIT)
    assert shares == {
        ("math", None): 0.55, ("general_qa", "on"): 0.11, ("general_qa", "off"): 0.11,
        ("instruction_following", "on"): 0.065, ("instruction_following", "off"): 0.065, ("tool_calling", None): 0.10,
    }  # fmt: skip
    assert sum(shares.values()) == pytest.approx(1.0)
    assert builder.resolve_stratum_shares(builder.SHARES, ()) == {
        (category, None): share for category, share in builder.SHARES.items()
    }
    with pytest.raises(ValueError, match="unknown categories for the thinking split"):
        builder.resolve_stratum_shares(builder.SHARES, ("poetry",))
    with pytest.raises(ValueError, match="parts that sum to 1"):
        builder.resolve_stratum_shares({**builder.SHARES, "math": 0.5}, SPLIT)


def test_the_mix_asked_for_is_55_22_13_10_with_qa_and_instructions_split():
    assert builder.SHARES == {
        "math": 0.55, "general_qa": 0.22, "instruction_following": 0.13, "tool_calling": 0.10,
    }  # fmt: skip
    assert set(builder.THINKING_SPLIT) == {"general_qa", "instruction_following"}


def test_draw_strata_hits_every_share_and_halves_thinking_by_tokens_not_by_rows():
    draw = builder.draw_strata(_eligible(), builder.SHARES, SPLIT, seed=7)
    assert draw["binding_stratum"] == ["math"] and draw["target_supervised_tokens"] == pytest.approx(10_000)
    assert draw["supervised_tokens"] == 10_000 and draw["rows"] == sum(DRAWN.values()) == 167
    categories = draw["categories"]
    assert {name: entry["rows"] for name, entry in categories.items()} == DRAWN
    assert {name: entry["supervised_tokens"] for name, entry in categories.items()} == {
        "math": 5_500, "general_qa": 2_200, "instruction_following": 1_300, "tool_calling": 1_000,
    }  # fmt: skip
    qa, instructions = categories["general_qa"]["thinking"], categories["instruction_following"]["thinking"]
    assert (qa["on"]["rows"], qa["off"]["rows"]) == (11, 22)                 # twice the rows, the same tokens
    assert qa["on"]["supervised_tokens"] == qa["off"]["supervised_tokens"] == 1_100
    assert (instructions["on"]["rows"], instructions["off"]["rows"]) == (13, 26)
    assert instructions["on"]["share_of_the_category"] == instructions["off"]["share_of_the_category"] == 0.5
    assert categories["math"]["thinking"]["off"]["rows"] == 0 and not categories["math"]["thinking_split"]
    assert draw["largest_share_error"] == pytest.approx(0.0) and draw["largest_thinking_error"] == 0.0
    assert len(set(draw["ids"])) == 167 and draw["ids"] == sorted(draw["ids"])


def test_draw_strata_is_seeded_and_takes_eligible_rows_only():
    eligible = _eligible()
    first = builder.draw_strata(eligible, builder.SHARES, SPLIT, seed=7)
    assert first == builder.draw_strata(eligible, builder.SHARES, SPLIT, seed=7)
    other = builder.draw_strata(eligible, builder.SHARES, SPLIT, seed=8)
    assert other["ids"] != first["ids"] and other["supervised_tokens"] == first["supervised_tokens"]
    known = {row["id"] for rows in eligible.values() for row in rows}
    assert set(first["ids"]) <= known and set(other["ids"]) <= known


def test_draw_strata_refuses_an_empty_stratum_and_halves_it_cannot_balance():
    eligible = _eligible()
    without_on = {**eligible, "general_qa": [row for row in eligible["general_qa"] if not row["thinking"]]}
    with pytest.raises(ValueError, match=r"no eligible supervised token in .*'general_qa', 'on'"):
        builder.draw_strata(without_on, builder.SHARES, SPLIT, seed=7)

    coarse = [_record(f"general_qa/big{index}/on", "general_qa", 70) for index in range(20)]
    lumpy = {**eligible, "general_qa": coarse + [row for row in eligible["general_qa"] if not row["thinking"]]}
    with pytest.raises(ValueError, match="thinking-on is outside 0.01 of half the tokens of a split category"):
        builder.draw_strata(lumpy, builder.SHARES, SPLIT, seed=7)                # 1,050 against 1,100


# ---------------------------------------------------------------------------
# The selection check
# ---------------------------------------------------------------------------


def test_verify_selection_names_every_broken_promise():
    held = {"ids": {"general_qa/h/off"}, "prompts": {"a held-out prompt"}, "problems": {"train_math/9"}}
    good = [
        _record("train_math/1/s0", "math", 100, correct=True),
        _record("general_qa/a/on", "general_qa", 50),
        _record("tool_calling/t/on", "tool_calling", 25),
    ]
    builder.verify_selection(good, held, max_length=8192)
    cases = {
        "1 math rows are not teacher-correct": _record("train_math/2/s0", "math", 100, correct=False),
        "1 math rows are not teacher-correct; ": _record("train_math/3/s0", "math", 100, correct=None),
        "1 rows render to more than 8192 tokens": _record("general_qa/long/on", "general_qa", 50, rendered=8193),
        "1 ids are met more than once": _record("tool_calling/t/on#2", "tool_calling", 25, key="another prompt"),
        "1 prompts are met more than once": _record("general_qa/b/on", "general_qa", 50, key="general_qa/a/on"),
        "1 problems are met more than once": _record("train_math/1/s1", "math", 100, correct=True),
        "1 ids are held out": _record("general_qa/h/off", "general_qa", 50, thinking=False),
        "1 prompts are held out": _record("general_qa/c/on", "general_qa", 50, key="a held-out prompt"),
        "1 problems are held out": _record("train_math/9/s0", "math", 100, correct=True),
    }
    for message, row in cases.items():
        with pytest.raises(ValueError, match=message.rstrip("; ")):
            builder.verify_selection([*good, row], held, max_length=8192)
    builder.verify_selection([*good, _record("general_qa/long/on", "general_qa", 50, rendered=8192)], held,
                             max_length=8192)  # fmt: skip


# ---------------------------------------------------------------------------
# A made-up mix, end to end
# ---------------------------------------------------------------------------


def test_build_mix_writes_the_drawn_rows_and_the_held_out_split_and_leaves_the_source_alone(tmp_path):
    source, out = _made_up_mix(tmp_path / "source"), tmp_path / "out"
    before = _digests(source)
    manifest = builder.build_mix(source, out, name="toy", seed=7, evaluation_requests=source / "requests.jsonl")
    assert _digests(source) == before

    assert (manifest["rows"], manifest["supervised_tokens"]) == (167, 10_000)
    assert manifest["training"]["optimizer_steps_one_epoch"] == 21          # ceil(ceil(167 / 4) / 2)
    assert manifest["training"]["rows_per_optimizer_step"] == 8 and manifest["training"]["max_length"] == 8192
    assert {name: entry["rows"] for name, entry in manifest["categories"].items()} == DRAWN
    assert manifest["math"] == {
        "rows_in_the_source": 87, "eligible_rows": 85, "eligible_rows_teacher_correct": 55,
        "chosen_rows_teacher_correct": 55, "chosen_rows_not_teacher_correct": 0,
    }  # fmt: skip
    assert manifest["refused_candidates"]["math"] == {
        "over_max_length": 1, "held_out": 1, "repeated_copy": 0, "repeated_prompt": 0,
    }  # fmt: skip
    assert manifest["refused_candidates"]["tool_calling"]["repeated_copy"] == 1
    assert manifest["evaluation_prompts_checked"]["found_in_an_evaluation_prompt"] == 0
    assert manifest == json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    loaded = datasets.load_from_disk(str(out / "dataset"))
    assert set(loaded) == {"train", "test"} and loaded["train"].column_names == list(builder.COLUMNS)
    assert all(feature.dtype == "string" for feature in loaded["train"].features.values())
    train_ids, held = loaded["train"]["id"], training_mix.read_jsonl(source / "heldout.jsonl")
    assert len(train_ids) == len(set(train_ids)) == 167
    assert [dict(row) for row in loaded["test"]] == [{c: row.get(c) for c in builder.COLUMNS} for row in held]
    assert (out / "heldout.jsonl").read_bytes() == (source / "heldout.jsonl").read_bytes()
    assert manifest["held_out"]["rows"] == 2 and manifest["held_out"]["sha256"] == before["heldout.jsonl"]

    math_ids = sorted(row_id for row_id in train_ids if row_id.startswith("train_math"))
    assert math_ids == sorted(f"train_math/{index}/s0" for index in range(CORRECT_MATH_ROWS))
    assert not {"train_math/900/s0", "train_math/901/s1", "tool_calling/000/on#2"} & set(train_ids)
    stored = {row["id"]: row for row in training_mix.iter_jsonl(source / "mix.jsonl")}
    assert all(dict(row) == {c: stored[row["id"]].get(c) for c in builder.COLUMNS} for row in loaded["train"])
    off = [row for row in loaded["train"] if not training_mix.from_halo_row(row)["thinking"]]
    assert len(off) == 22 + 26 and all(row["id"].endswith("/off") for row in off)
    digest = hashlib.sha256("".join(f"{row_id}\n" for row_id in train_ids).encode("utf-8")).hexdigest()
    assert manifest["train_ids_sha256"] == digest
    assert [row["id"] for row in training_mix.iter_jsonl(out / "row_stats.jsonl")] == train_ids
    assert sum(row["supervised_tokens"] for row in training_mix.iter_jsonl(out / "row_stats.jsonl")) == 10_000
    assert audit.optimizer_steps(16_407, 4, 2) == 2_051                     # the formula on Run C's rows


def test_build_mix_refuses_a_used_directory_an_evaluation_prompt_and_a_source_without_verdicts(tmp_path):
    source = _made_up_mix(tmp_path / "source")
    used = tmp_path / "used"
    used.mkdir()
    (used / "leftover.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="is not empty"):
        builder.build_mix(source, used, name="toy", evaluation_requests=source / "requests.jsonl")

    leaking = tmp_path / "leaking.jsonl"
    _write_jsonl(leaking, [{"id": "dev/2", "prompt": f"<bos><|turn>user\n{_prompt('train_math/3/s0')}<turn|>"}])
    with pytest.raises(ValueError, match="1 chosen rows open with an evaluation prompt"):
        builder.build_mix(source, tmp_path / "leak", name="toy", evaluation_requests=leaking)
    assert not (tmp_path / "leak").exists()

    unjudged = _made_up_mix(tmp_path / "unjudged", correctness=False)
    with pytest.raises(ValueError, match="records no teacher_correct"):
        builder.build_mix(unjudged, tmp_path / "none", name="toy", evaluation_requests=source / "requests.jsonl")


def test_main_prints_the_shares_and_the_steps_and_says_when_it_cannot(tmp_path, capsys):
    source, out = _made_up_mix(tmp_path / "source"), tmp_path / "out"
    arguments = ["--source", str(source), "--evaluation-requests", str(source / "requests.jsonl"), "--seed", "7"]
    tracked = tmp_path / "manifests" / "toy.json"
    assert builder.main([*arguments, "--out", str(out), "--manifest", str(tracked)]) == 0
    printed = capsys.readouterr().out
    assert "general_qa: 33 rows, 2,200 supervised tokens, share 22.00% (target 22%)" in printed
    assert "on 11 rows / 1,100 (50.00%), off 22 rows / 1,100 (50.00%)" in printed
    assert "167 rows, 10,000 supervised tokens; 21 optimizer steps at batch 4x2" in printed
    assert json.loads(tracked.read_text(encoding="utf-8"))["name"] == "out"
    assert builder.main([*arguments, "--out", str(out)]) == 1
    assert "NOT built:" in capsys.readouterr().out
