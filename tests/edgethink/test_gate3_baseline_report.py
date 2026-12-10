"""CPU tests of the Gate 3 baseline table: statistics on stored completions and the checks that keep two
checkpoints comparable. No model and no engine: the completions are written by hand or by the toy backend."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from evaluation.generation import GenerationSettings, ToyBackend

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import gate3_baseline_report as report  # noqa: E402
import offline_generation  # noqa: E402
import run_retention_eval  # noqa: E402
import train_grpo  # noqa: E402


def test_wilson_interval_and_paired_difference():
    low, high = report.wilson_interval(75, 150)
    assert low == pytest.approx(0.4209, abs=1e-4) and high == pytest.approx(0.5791, abs=1e-4)
    assert report.wilson_interval(0, 40)[0] == 0.0 and report.wilson_interval(40, 40)[1] == 1.0
    with pytest.raises(ValueError):
        report.wilson_interval(0, 0)

    baseline = [True] * 60 + [False] * 40
    arm = [True] * 40 + [False] * 20 + [True] * 5 + [False] * 35      # loses 20 items, gains 5
    paired = report.paired_difference(baseline, arm)
    assert paired["difference"] == pytest.approx(-0.15)
    assert (paired["baseline_only_correct"], paired["arm_only_correct"], paired["n"]) == (20, 5, 100)
    assert paired["ci95"][0] < -0.15 < paired["ci95"][1] < 0.0          # the loss is outside sampling noise
    assert paired == report.paired_difference(baseline, arm)            # a fixed seed: the same interval every time
    same = report.paired_difference(baseline, baseline)
    assert same["difference"] == 0.0 and same["ci95"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        report.paired_difference(baseline, arm[:-1])


def test_generation_statistics_reads_tokens_truncation_and_repetition():
    looping = [1, 2, 3, 4, 5, 6, 7, 8] * 3                              # one 8-gram three times
    records = [
        {"id": "dev_math::a", "num_tokens": 24, "truncated": True, "token_ids": looping, "prompt_tokens_match": True},
        {"id": "dev_math::b", "num_tokens": 10, "truncated": False, "token_ids": list(range(10)),
         "prompt_tokens_match": True},
    ]
    stats = report.generation_statistics(records)
    assert stats["mean_completion_tokens"] == 17.0 and stats["max_completion_tokens"] == 24
    assert stats["truncation_rate"] == 0.5 and stats["num_truncated"] == 1
    assert stats["repetition_8gram_rate"] == 0.5 and stats["num_looping_completions"] == 1
    assert stats["prompt_token_mismatches"] == 0
    with pytest.raises(ValueError, match="no sampled token ids"):
        report.generation_statistics([{**records[0], "token_ids": None}])
    with pytest.raises(ValueError, match="disagree"):
        report.generation_statistics([{**records[1], "num_tokens": 11}])


def _scored_run(tmp_path: Path, suites, label: str, skill: float, baseline: Path | None = None) -> Path:
    """Toy completions stored the way the vLLM job stores them (ids prefixed, sampled token ids kept), then scored
    by the real scorers through ``--completions-from``."""
    settings = GenerationSettings(max_new_tokens=2048, seed=0)
    out = tmp_path / label
    out.mkdir()
    toy = ToyBackend(skill=skill, mean_tokens=64)
    with open(out / "completions.jsonl", "w", encoding="utf-8") as handle:
        for category in run_retention_eval.RETENTION_CATEGORIES:
            requests = run_retention_eval.build_requests(category, suites[category])
            for completion in toy.generate(requests, settings):
                record = {
                    **completion,
                    "id": f"{category}::{completion['id']}",
                    "token_ids": list(range(completion["num_tokens"])),
                    "prompt_tokens_match": True,
                }
                handle.write(json.dumps(record) + "\n")
    arguments = ["--completions-from", str(out / "completions.jsonl"), "--out", str(out), "--label", label,
                 "--max-new-tokens", "2048"]
    if baseline is not None:
        arguments += ["--baseline-report", str(baseline / "summary.json")]
    assert run_retention_eval.main(arguments) in (0, 2)
    return out


def test_report_compares_two_scored_checkpoints(tmp_path):
    if not (run_retention_eval.DEFAULT_SUITES_DIR / "dev_math.jsonl").exists():
        pytest.skip("the frozen retention suites are not built on this machine")
    suites = run_retention_eval.load_suites(run_retention_eval.DEFAULT_SUITES_DIR)
    bf16 = _scored_run(tmp_path, suites, "bf16", 1.0)
    arm = _scored_run(tmp_path, suites, "w3_ptq_g128", 0.5, baseline=bf16)

    built = report.build_report(
        bf16, bf16 / "completions.jsonl", arm, arm / "completions.jsonl", arm_label="w3_ptq_g128"
    )
    assert built["sealed_benchmarks_touched"] is False and built["seeds_per_checkpoint"] == 1
    assert (built["baseline"]["label"], built["arm"]["label"]) == ("bf16", "w3_ptq_g128")
    for category in report.CATEGORIES:
        base, other = built["baseline"]["categories"][category], built["arm"]["categories"][category]
        diff = built["arm_minus_baseline"][category]
        assert diff["difference"] == pytest.approx(other["score"] - base["score"]) and diff["n"] == base["n"]
        assert base["ci95_wilson"][0] <= base["score"] <= base["ci95_wilson"][1]
        assert base["generation"]["n"] == base["n"] and base["generation"]["mean_completion_tokens"] > 0
    assert built["baseline"]["categories"]["dev_math"]["score"] == 1.0
    # Every toy completion is far shorter than either budget, so A(B) is the accuracy itself.
    for block in (built["baseline"], built["arm"]):
        dev = block["categories"]["dev_math"]
        assert dev["accuracy_within_tokens"] == {"1024": dev["score"], "2048": dev["score"]}
    assert built["arm"]["categories"]["dev_math"]["score"] < 1.0
    assert built["arm_minus_baseline"]["dev_math"]["relative_retention"] < 1.0
    ifeval, bfcl = built["baseline"]["categories"]["ifeval"], built["baseline"]["categories"]["bfcl_tool_use"]
    assert (ifeval["n_thinking_on"], ifeval["n_thinking_off"]) == (80, 80)
    assert (bfcl["n_call_items"], bfcl["n_irrelevance_items"]) == (120, 40)
    assert built["retention_gate"] is not None

    table = report.markdown_table(built)
    for needle in ("dev_math (150)", "thinking on (80)", "thinking off (80)", "call items (120)",
                   "irrelevance items (40)", "8-gram repetition rate", "Mean repeated 8-gram ratio",
                   "| bf16 | w3_ptq_g128 |", "A(1024): correct within 1,024 tokens",
                   "A(2048): correct within 2,048 tokens"):
        assert needle in table
    out = tmp_path / "gate3.json"
    arguments = ["--bf16", str(bf16), "--arm", str(arm), "--arm-label", "w3_ptq_g128", "--out", str(out)]
    assert report.main(arguments) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["markdown"] == table

    # The two runs must be the checkpoints they are said to be, on the same items.
    with pytest.raises(ValueError, match="not 'other'"):
        report.build_report(bf16, bf16 / "completions.jsonl", arm, arm / "completions.jsonl", arm_label="other")
    lines = (arm / "completions.jsonl").read_text(encoding="utf-8").splitlines()
    (tmp_path / "short.jsonl").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="scored items but"):
        report.build_report(bf16, bf16 / "completions.jsonl", arm, tmp_path / "short.jsonl")


def test_accuracy_within_a_token_budget_counts_correct_completions_that_fit():
    rows = [
        {"correct": True, "num_tokens": 1024},      # exactly at the first budget: counted there
        {"correct": True, "num_tokens": 1025},      # one token over it: counted at 2,048 only
        {"correct": True, "num_tokens": 2049},      # correct, too long for both
        {"correct": False, "num_tokens": 10},       # short and wrong: never counted
    ]
    assert report.TOKEN_BUDGETS == (1024, 2048)
    assert report.accuracy_within_budgets(rows) == {"1024": 0.25, "2048": 0.5}
    assert report.accuracy_within_budgets(rows, budgets=(4096,)) == {"4096": 0.75}
    assert report.accuracy_within_budgets(rows[3:]) == {"1024": 0.0, "2048": 0.0}


def test_report_refuses_scores_of_the_mock_backend(tmp_path):
    if not (run_retention_eval.DEFAULT_SUITES_DIR / "dev_math.jsonl").exists():
        pytest.skip("the frozen retention suites are not built on this machine")
    out = tmp_path / "toy"
    assert run_retention_eval.main(["--cpu-toy", "--out", str(out)]) == 0
    with pytest.raises(ValueError, match="mock backend"):
        report.checkpoint_block(out, out / "completions_dev_math.jsonl")


def test_fixture_groups_keep_a_reward_difference():
    def group(index, answers):
        completions = [
            {"text": f"<|channel>thought\nwork<channel|>\\boxed{{{answer}}}<turn|>", "num_tokens": 500,
             "truncated": False}
            for answer in answers
        ]
        return {"id": f"g{index}", "prompt": f"problem {index}", "answer": "4", "completions": completions}

    groups = [group(0, [4, 5, 4, 5]), group(1, [5, 5, 5, 5]), group(2, [4, 4, 4, 4]), group(3, [4, 5, 5, 5])]
    kept = offline_generation.groups_with_reward_spread(groups, "control")
    assert [g["id"] for g in kept] == ["g0", "g3"]                      # all wrong and all right carry no signal
    rewards = [row["rewards"] for row in train_grpo.build_offline_rows(kept, "control")]
    assert all(max(group) != min(group) for group in rewards)
