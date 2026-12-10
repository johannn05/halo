"""The GRPO learning-signal pilot: the problem pool, the rollout requests and the report on scored groups."""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import grpo_signal_pilot as pilot  # noqa: E402

pytestmark = pytest.mark.cpu


def _request(group, problem, answer, category="math"):
    return {
        "id": f"{group}/s0", "group": group, "prompt": f"<|turn>user\n{problem}<turn|>", "prompt_tokens": 9,
        "messages": [{"role": "user", "content": problem}], "problem": problem, "answer": answer,
        "category": category,
    }


def _dev(index, problem):
    prompt = f"<bos><|turn>user\n{problem}\n\nPut your final answer in \\boxed{{}}.<turn|>\n<|turn>model\n"
    return {"id": f"dev_math::dev_math-{index}", "prompt": prompt}


def test_the_pool_keeps_problems_the_teacher_got_wrong_and_leaves_out_held_out_and_dev_items():
    first = [
        _request("train_math/1", "What is 1+1?", "2"),
        _request("train_math/2", "What is 2+2?", "4"),
        _request("train_math/3", "What is  3+3?", "6"),          # the text of a dev_math item, spaced differently
        _request("train_math/4", "What is 4+4?", "8"),            # held out
        _request("train_math/5", "What is 5+5?", "10"),           # dev_math holds its source index
        _request("fixture/train_math/1", "What is 1+1?", "2"),    # not a pool problem
        _request("train_math/1", "What is 1+1?", "2"),            # a second sample of a problem
    ]
    second = [
        _request("train_math_v4/7", "What is 7+7?", "14"),
        _request("train_math_v4/8", "Name a colour.", "red", category="general_qa"),
    ]
    mix_rows = [
        {"id": "train_math/1/s0", "meta": {"teacher_correct": True}},
        {"id": "train_math/2/s0", "meta": {"teacher_correct": False}},
        {"id": "ultrachat/9", "meta": {}},
    ]
    pool, left_out = pilot.problem_pool(
        [first, second], mix_rows, ["train_math/4/s0", "tool_calling/1"], [_dev(3, "what is 3+3?"), _dev(5, "Other")]
    )
    assert [problem["group"] for problem in pool] == ["train_math/1", "train_math/2", "train_math_v4/7"]
    assert [problem["teacher"] for problem in pool] == ["correct", "incorrect", "no_training_row"]
    assert left_out == {
        "held_out": 1, "same_text_as_a_dev_math_item": 2, "gold_not_readable": 0, "repeated_request": 1
    }
    assert pool[1]["answer"] == "4"                               # the dataset's gold, whatever the teacher said


def test_every_rollout_of_every_problem_gets_its_own_seed():
    problems = [
        {"group": f"train_math/{i}", "prompt": "p", "prompt_tokens": 3, "messages": [], "problem": "q",
         "answer": str(i), "teacher": "correct"}
        for i in range(5)
    ]
    rows = pilot.rollout_requests(problems, rollouts=8, seed=11)
    assert len(rows) == 40 and len({row["id"] for row in rows}) == 40
    assert len({row["seed"] for row in rows}) == 40
    assert [row["id"] for row in rows[:2]] == ["train_math/0/g0", "train_math/0/g1"]
    assert {row["group"] for row in rows[8:16]} == {"train_math/1"} and rows[8]["answer"] == "1"
    assert rows == pilot.rollout_requests(problems, rollouts=8, seed=11)
    assert rows[0]["seed"] != pilot.rollout_requests(problems, rollouts=8, seed=12)[0]["seed"]


def _text(answer, boxed=True, thought="Work."):
    final = f"The answer is \\boxed{{{answer}}}." if boxed else f"The answer is {answer}."
    return f"<|channel>thought\n{thought}<channel|>{final}"


def _scenario():
    """Three problems of four rollouts: all right and short, mixed with one long right answer, all wrong."""
    plan = {
        "train_math/a": ("1", [(_text(1), 500)] * 4),
        "train_math/b": ("2", [(_text(2), 4096), (_text(2), 600), (_text(9), 300), (_text(2, boxed=False), 700)]),
        "train_math/c": ("3", [(_text(8), 1000), (_text(7), 8192), (pilot.THOUGHT_OPEN + _text(6), 200),
                               (_text(5), 900)]),
    }
    requests, completions = [], []
    for group, (answer, samples) in plan.items():
        for index, (text, tokens) in enumerate(samples):
            row_id = f"{group}/g{index}"
            requests.append({"id": row_id, "group": group, "problem": "q", "messages": [], "answer": answer,
                             "teacher": "incorrect" if group.endswith("c") else "correct"})
            completions.append({"id": row_id, "text": text, "num_tokens": tokens, "truncated": tokens >= 8192})
    return requests, completions


def test_the_report_counts_groups_with_a_gradient_under_each_arm():
    requests, completions = _scenario()
    job = {"summary": {"tokens_per_second": 1000.0},
           "cost": {"running_seconds": 120.0, "dollars": 0.09, "dollars_per_hour": 2.75, "flavor": "rtx-pro-6000"}}
    report = pilot.signal_report(requests, completions, job, round_one_problems=30)
    assert (report["problems"], report["group_size"], report["completions"]) == (3, 4, 12)
    assert report["pass_at_1"] == {"strict": 6 / 12, "relaxed": 7 / 12}
    assert report["pass_at_k"] == {"strict": 2 / 3, "relaxed": 2 / 3}
    assert report["groups"]["strict"] == {"all_wrong": 1, "mixed": 1, "all_right": 1}
    control, flagship = report["arms"]["control"], report["arms"]["flagship"]
    assert control["groups_with_a_nonzero_advantage"] == 1      # only the mixed group: right or wrong
    assert flagship["groups_with_a_nonzero_advantage"] == 1     # all-right group is short: equal rewards
    assert control["group_reward_std"]["zero"] == 2
    assert control["largest_reward_of_a_wrong_completion"] == 0.0
    assert flagship["largest_reward_of_a_wrong_completion"] == 0.0   # short wrong answers earn nothing
    assert report["share_of_correct_longer_than_budget"] == 1 / 6
    assert report["truncation_rate"] == 1 / 12
    assert report["thought_opened_twice_in_a_row"] == 1
    assert report["tokens"]["correct"]["n"] == 6 and report["tokens"]["incorrect"]["n"] == 6
    assert report["by_teacher_verdict"]["incorrect"] == {"problems": 1, "pass_at_1": 0.0, "pass_at_k": 0.0}
    tokens = sum(completion["num_tokens"] for completion in completions)
    assert report["throughput"]["seconds_outside_generation"] == pytest.approx(120.0 - tokens / 1000.0)
    expected = 120.0 - tokens / 1000.0 + 120 * (tokens / 12) / 1000.0
    assert report["projection"]["rollouts"] == 120
    assert report["projection"]["seconds"] == pytest.approx(expected)
    assert report["projection"]["dollars"] == pytest.approx(expected / 3600 * 2.75)


def test_a_long_right_answer_in_an_all_right_group_gives_the_length_arm_a_gradient_and_not_the_control():
    requests, completions = _scenario()
    completions[0] = {**completions[0], "num_tokens": 5000}
    report = pilot.signal_report(requests, completions)
    assert report["arms"]["control"]["groups_with_a_nonzero_advantage"] == 1
    assert report["arms"]["flagship"]["groups_with_a_nonzero_advantage"] == 2
    assert "projection" not in report


def test_equally_long_right_answers_carry_no_gradient_and_the_projection_uses_the_measured_generation_time():
    requests, completions = _scenario()
    for index in range(4):
        completions[index] = {**completions[index], "num_tokens": 3000}   # all right, all 0.75 under the hinge
    job = {"summary": {"tokens_per_second": 1000.0, "generation_seconds": 30.0},
           "cost": {"running_seconds": 130.0, "dollars": 0.1, "dollars_per_hour": 2.75}}
    report = pilot.signal_report(requests, completions, job, round_one_problems=6)
    assert report["arms"]["flagship"]["groups_with_a_nonzero_advantage"] == 1
    assert report["arms"]["flagship"]["group_reward_std"]["zero"] == 2
    assert report["throughput"]["seconds_outside_generation"] == pytest.approx(100.0)
    mean = sum(c["num_tokens"] for c in completions) / 12
    assert report["projection"]["seconds"] == pytest.approx(100.0 + 24 * mean / 1000.0)
    assert "projection" not in pilot.signal_report(requests, completions, {"summary": {}, "cost": {}})


def test_a_group_that_lost_a_rollout_is_not_scored(tmp_path):
    requests, completions = _scenario()
    report = pilot.signal_report(requests, [c for c in completions if c["id"] != "train_math/a/g3"])
    assert report["problems"] == 2
    with pytest.raises(ValueError, match="no complete group"):
        pilot.signal_report(requests[:1], [])
    out = tmp_path / "report.json"
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in requests), encoding="utf-8")
    (tmp_path / "c.jsonl").write_text("".join(json.dumps(c) + "\n" for c in completions), encoding="utf-8")
    assert pilot.main(["report", "--requests", str(tmp_path / "r.jsonl"), "--completions",
                       str(tmp_path / "c.jsonl"), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["problems"] == 3
