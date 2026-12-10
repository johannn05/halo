"""CPU tests for the depth-vs-breadth sentinel: equal budgets, the gold-free vote, cost accounting, the analysis."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import deploy_bench_22f as bench  # noqa: E402
import depth_breadth_sentinel_23 as sentinel  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402

from evaluation.parsing import THOUGHT_END, THOUGHT_START  # noqa: E402

pytestmark = pytest.mark.cpu
needs_frozen_queue = pytest.mark.skipif(
    not (bench.LOG_DIR / bench.REQUESTS_MANIFEST).exists() or not bench.SEED_REQUESTS[0].exists(),
    reason="the frozen request files are local, not tracked",
)
ROWS = [
    {"id": "ifeval::7", "prompt": "p", "prompt_tokens": 9, "max_tokens": 8192, "seed": 3, "thinking": True},
    {"id": "dev_math::dev_math-1", "prompt": "q1", "prompt_tokens": 40, "max_tokens": 8192, "seed": 11, "thinking": True},
    {"id": "dev_math::dev_math-2", "prompt": "q2", "prompt_tokens": 50, "max_tokens": 8192, "seed": 12, "thinking": True},
]  # fmt: skip


def answer(value: str) -> str:
    return f"{THOUGHT_START}work{THOUGHT_END}The answer is \\boxed{{{value}}}"


def record(k: int, index: int, problem: str, text: str, tokens: int = 100, truncated: bool = False) -> dict:
    return {"id": sentinel.sample_id(k, index, f"dev_math::{problem}"), "text": text, "num_tokens": tokens,
            "truncated": truncated}  # fmt: skip


def outcome(correct: bool, sample_accuracy: float, k: int = 1) -> dict:
    return {"k": k, "correct": correct, "sample_accuracy": sample_accuracy}


# ---------------------------------------------------------------------------
# Equal budgets
# ---------------------------------------------------------------------------


def test_every_arm_has_the_same_aggregate_budget():
    assert [sentinel.sample_cap(k) for k in sentinel.ARMS] == [16000, 8000, 4000]
    assert {k * sentinel.sample_cap(k) for k in sentinel.ARMS} == {sentinel.AGGREGATE_TOKENS}
    with pytest.raises(ValueError, match="not an arm"):
        sentinel.sample_cap(3)


@needs_frozen_queue
def test_the_longest_sample_fits_the_server():
    queue = bench.read_jsonl(sentinel.frozen_uploads()["requests_seed0.jsonl"])
    longest = max(int(row["prompt_tokens"]) for row in queue if row["id"].startswith("dev_math::"))
    assert longest + sentinel.AGGREGATE_TOKENS + 8 <= sentinel.modal_eval.VLLM_MAX_MODEL_LEN
    assert len(sentinel.sentinel_requests(queue, 4)) == 4 * 150


@pytest.mark.parametrize("k", sentinel.ARMS)
def test_requests_are_k_capped_samples_of_each_math_prompt(k):
    requests = sentinel.sentinel_requests(ROWS, k)
    assert len(requests) == 2 * k
    assert {request["max_tokens"] for request in requests} == {sentinel.AGGREGATE_TOKENS // k}
    assert [sentinel.parse_sample_id(request["id"]) for request in requests[:k]] == [
        (k, index, "dev_math::dev_math-1") for index in range(k)
    ]
    assert all(request["prompt"] == "q1" and request["prompt_tokens"] == 40 for request in requests[:k])
    assert all(request["id"].partition("::")[2] in {"dev_math-1", "dev_math-2"} for request in requests)


def test_no_two_samples_share_a_seed_and_none_reuses_the_frozen_run():
    seeds = [request["seed"] for k in sentinel.ARMS for request in sentinel.sentinel_requests(ROWS, k)]
    assert len(seeds) == len(set(seeds)) == 2 * sum(sentinel.ARMS)
    frozen = {row["seed"] + stride * bench.SEED_STRIDE for row in ROWS for stride in range(3)}
    assert not frozen & set(seeds)


def test_budget_report_counts_what_each_cap_cuts():
    items = [{"tokens": 1000, "strict": True}, {"tokens": 4001, "strict": True}, {"tokens": 4000, "strict": True},
             {"tokens": 9000, "strict": False}]  # fmt: skip
    report = sentinel.budget_report(items, caps=(4000, 8000))
    assert report["per_sample_cap"] == {"1": 16000, "2": 8000, "4": 4000}
    assert report["caps"]["4000"] == {"truncated_of_all": 2, "truncated_of_all_rate": 0.5, "truncated_of_correct": 1,
                                      "truncated_of_correct_rate": pytest.approx(1 / 3)}  # fmt: skip
    assert report["caps"]["8000"]["truncated_of_correct"] == 0 and report["caps"]["8000"]["truncated_of_all"] == 1


# ---------------------------------------------------------------------------
# The vote
# ---------------------------------------------------------------------------


def test_vote_reads_the_normalized_boxed_answer_after_the_thought():
    assert sentinel.vote_of(answer("\\dfrac{2}{4}"), False) == sentinel.vote_of(answer("0.5"), False) == "1/2"
    assert sentinel.vote_of(answer("1,000"), False) == "1000"


@pytest.mark.parametrize(
    ("text", "truncated"),
    [
        (answer("4"), True),
        (f"{THOUGHT_START}work{THOUGHT_END}The answer is 4", False),
        (f"{THOUGHT_START}the answer is \\boxed{{4}} but I keep thinking", False),
        (f"{THOUGHT_START}work{THOUGHT_END}\\boxed{{4", False),
        ("", False),
    ],
)
def test_truncated_and_invalid_samples_cast_no_vote(text, truncated):
    assert sentinel.vote_of(text, truncated) is None


def test_plurality_majority_and_no_votes():
    assert sentinel.plurality(["3", "4", "4", None]) == {"answer": "4", "winner_index": 1, "votes": 2,
                                                         "valid_votes": 3, "tied": False}  # fmt: skip
    assert sentinel.plurality([None, None])["winner_index"] is None
    assert sentinel.plurality([])["answer"] is None


def test_plurality_ties_go_to_the_earliest_sample():
    assert sentinel.plurality(["7", "4", "4", "7"]) | {"votes": 0} == {"answer": "7", "winner_index": 0, "votes": 0,
                                                                       "valid_votes": 4, "tied": True}  # fmt: skip
    assert sentinel.plurality([None, "9", "2"])["answer"] == "9"
    assert sentinel.plurality(["2", "9"])["answer"] == "2" and sentinel.plurality(["9", "2"])["answer"] == "9"


def test_plurality_has_no_gold_argument():
    assert list(inspect.signature(sentinel.plurality).parameters) == ["votes"]
    assert list(inspect.signature(sentinel.vote_of).parameters) == ["text", "truncated"]


# ---------------------------------------------------------------------------
# Scoring an arm and its cost
# ---------------------------------------------------------------------------


def k4_records() -> tuple[list[dict], dict]:
    records = [
        record(4, 0, "dev_math-1", answer("5"), 900),
        record(4, 1, "dev_math-1", answer("4"), 800),
        record(4, 2, "dev_math-1", answer("4"), 700),
        record(4, 3, "dev_math-1", "cut" * 9, 4000, truncated=True),
        record(4, 0, "dev_math-2", answer("8"), 500),
        record(4, 1, "dev_math-2", f"{THOUGHT_START}loop", 4000, truncated=True),
        {"id": sentinel.sample_id(4, 2, "dev_math::dev_math-2"), "error": "TimeoutError"},
        record(4, 3, "dev_math-2", answer("6"), 600),
    ]
    strict = [False, True, True, False, False, False, None, True]
    graded = {r["id"]: {"strict": s} for r, s in zip(records, strict, strict=True) if s is not None}
    return records, graded


def test_arm_is_correct_when_the_chosen_sample_is():
    records, graded = k4_records()
    outcomes = sentinel.score_arm(records, graded, 4)
    first, second = outcomes["dev_math::dev_math-1"], outcomes["dev_math::dev_math-2"]
    assert first["plurality"]["answer"] == "4" and first["correct"] is True
    assert first["sample_accuracy"] == 0.5 and first["tokens"] == 6400 and first["unsuccessful_samples"] == 1
    # 8 and 6 tie at one vote each: the earlier sample wins although the later one is the correct one.
    assert second["plurality"] | {"votes": 1} == {"answer": "8", "winner_index": 0, "votes": 1, "valid_votes": 2,
                                                  "tied": True}  # fmt: skip
    assert second["correct"] is False and second["any_sample_correct"] is True
    assert second["tokens"] == 5100 and second["unsuccessful_samples"] == 2


def test_arm_refuses_missing_duplicate_or_foreign_samples():
    records, graded = k4_records()
    with pytest.raises(ValueError, match="samples"):
        sentinel.score_arm(records[:-1], graded, 4)
    with pytest.raises(ValueError, match="not one sample"):
        sentinel.score_arm([*records, records[0]], graded, 4)
    with pytest.raises(ValueError, match="not one sample"):
        sentinel.score_arm(records, graded, 2)


def test_grading_calls_never_name_a_problem_twice():
    records, _ = k4_records()
    calls = []

    def grade(batch, suite_items):
        problems = [str(r["id"]).partition("::")[2] for r in batch]
        assert len(set(problems)) == len(problems), "the locked grader refuses repeated item ids"
        calls.append([r["id"] for r in batch])
        return {r["id"]: {"strict": True} for r in batch}

    graded = sentinel.grade_by_sample(records, [], grade)
    assert len(calls) == 4 and len(graded) == 7  # the failed sample is not graded
    assert set(graded) == {r["id"] for r in records if "error" not in r}


def test_cost_counts_every_sample_including_the_unsuccessful():
    records, graded = k4_records()
    cost = sentinel.cost_accounting(sentinel.score_arm(records, graded, 4), {"gpu_seconds": 30.0, "wall_seconds": 30.0})
    assert cost["samples"] == 8 and cost["generated_tokens"] == 11500
    assert (cost["failed_samples"], cost["truncated_samples"], cost["non_voting_samples"]) == (1, 2, 3)
    assert cost["correct"] == 1 and cost["accuracy"] == 0.5 and cost["tokens_per_correct"] == 11500
    assert cost["gpu_seconds_per_correct"] == 30.0 and cost["tied_votes"] == 1 and cost["any_sample_correct"] == 2
    assert cost["max_tokens_on_one_problem"] == 6400 <= sentinel.AGGREGATE_TOKENS


def test_cost_per_correct_is_none_when_nothing_is_correct():
    records = [record(1, 0, "dev_math-1", answer("5"))]
    outcomes = sentinel.score_arm(records, {records[0]["id"]: {"strict": False}}, 1)
    cost = sentinel.cost_accounting(outcomes, {"gpu_seconds": 5.0, "wall_seconds": 5.0})
    assert cost["tokens_per_correct"] is None and cost["gpu_seconds_per_correct"] is None


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------


def synthetic(gain_first: bool) -> dict:
    """40 problems. Both precisions: the long sample solves the first 20. The second precision's votes solve the
    same 20; the first precision's votes solve 30 when ``gain_first``."""
    ids = [f"dev_math::p{index}" for index in range(40)]
    arms = {}
    for precision in ("affine_w3", "marlin_w4"):
        solved = 30 if gain_first and precision == "affine_w3" else 20
        arms[precision] = {
            1: {i: outcome(n < 20, float(n < 20)) for n, i in enumerate(ids)},
            2: {i: outcome(n < solved, 0.5 if n < 20 else 0.0, 2) for n, i in enumerate(ids)},
            4: {i: outcome(n < solved, 0.5 if n < 20 else 0.0, 4) for n, i in enumerate(ids)},
        }
    return arms


def test_net_splits_exactly_into_cap_effect_and_vote_gain():
    report = sentinel.analyze(synthetic(True), resamples=300, seed=1)
    estimates = report["estimates"]
    for precision in ("affine_w3", "marlin_w4"):
        for k in (2, 4):
            parts = [estimates[f"{precision}.k{k}.{part}"]["estimate"] for part in ("net", "cap_effect", "vote_gain")]
            assert parts[0] == pytest.approx(parts[1] + parts[2])
    assert estimates["affine_w3.k1.accuracy"]["estimate"] == 0.5
    assert estimates["affine_w3.k4.net"]["estimate"] == pytest.approx(0.25)
    assert estimates["affine_w3.k4.cap_effect"]["estimate"] == pytest.approx(-0.25)
    assert estimates["affine_w3.k4.vote_gain"]["estimate"] == pytest.approx(0.5)
    assert estimates["marlin_w4.k4.net"]["estimate"] == 0.0


def test_interaction_is_the_difference_of_the_two_precisions_gains():
    report = sentinel.analyze(synthetic(True), resamples=400, seed=2)
    interaction = report["estimates"]["interaction.k4.net"]
    assert interaction["estimate"] == pytest.approx(0.25) and interaction["ci95"][0] > 0
    assert report["interaction_is"] == "affine_w3 minus marlin_w4"
    assert report["interaction_net_holm_p"]["k4"] < 0.05 and "differs" in report["verdict"]
    # The same vote gain in both precisions is a plurality effect and no interaction.
    flat = sentinel.analyze(synthetic(False), resamples=400, seed=2)
    assert flat["estimates"]["interaction.k4.net"]["estimate"] == 0.0
    assert flat["estimates"]["affine_w3.k4.vote_gain"]["estimate"] == pytest.approx(0.25)
    assert flat["interaction_net_holm_p"] == {"k2": 1.0, "k4": 1.0} and "no precision x K" in flat["verdict"]


def test_analysis_is_reproducible_and_needs_the_same_problems():
    arms = synthetic(True)
    assert sentinel.analyze(arms, resamples=200, seed=5) == sentinel.analyze(arms, resamples=200, seed=5)
    del arms["marlin_w4"][4]["dev_math::p0"]
    with pytest.raises(ValueError, match="does not hold the problems"):
        sentinel.analyze(arms, resamples=10)


def test_holm():
    assert sentinel.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
    assert sentinel.holm({"a": 0.03, "b": 0.02, "c": 0.5}) == {"b": pytest.approx(0.06), "a": pytest.approx(0.06),
                                                               "c": 0.5}  # fmt: skip
    assert sentinel.holm({"a": 0.9, "b": 0.8}) == {"b": 1.0, "a": 1.0}


# ---------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------


def test_interactive_latency_times_each_problem_with_its_k_streams(monkeypatch):
    seen = []

    def trial(requests, concurrency):
        seen.append(([request["id"] for request in requests], concurrency))
        return [{"id": request["id"]} for request in requests], 2.0 * len(seen)

    monkeypatch.setattr(bench, "run_trial", trial)
    requests = sentinel.sentinel_requests(ROWS, 2)
    report = sentinel.interactive_latency(requests, 2, deadline=float("inf"))
    assert [concurrency for _, concurrency in seen] == [2, 2]
    assert all(len({sentinel.parse_sample_id(i)[2] for i in ids}) == 1 and len(ids) == 2 for ids, _ in seen)
    assert report["problems"] == 2 and report["seconds_to_last_sample"]["max"] == 4.0
    assert sentinel.interactive_latency(requests, 2, deadline=0.0)["problems"] == 0


def test_job_compares_two_quantizations_of_one_master():
    assert list(sentinel.PRECISIONS) == ["affine_w3", "marlin_w4"]
    targets = [bench.TARGETS[name] for name in sentinel.PRECISIONS.values()]
    assert [target.ple for target in targets] == ["int8", "int8"]
    decoders = [bench.DECODERS[target.decoder] for target in targets]
    # Arm B-350 both: its continuous master for the anchor's grid, its snapped export for the Marlin codes.
    assert [decoder.source for decoder in decoders] == ["arm_b_master", "arm_b_export"]
    assert decoders[0].expected_sha256 == bench.ARM_B_AFFINE_DECODER_SHA256 == (
        "785d7c7eb72aea6afc5a8b56edde71062e504c94dc282f8aaa4ceeb9b881bbf6"
    )
    assert decoders[1].expected_sha256 == bench.c1.EXPECTED_ARM_B_DECODER_SHA256
    # Not the same codes: an interaction would otherwise be null by construction.
    assert decoders[0].expected_sha256 != decoders[1].expected_sha256
    assert "arm_b_mixed_w3w4_ple_int8" not in sentinel.PRECISIONS.values()
    paths = [module["path"] for module in bench.load_modules() if module["quantized"]]
    spec = bench.load_b1_spec()
    grids = [{bench.grid_bits(t.decoder, path, spec) for path in paths} for t in targets]
    words = [{bench.word_bits(t.decoder, path, spec) for path in paths} for t in targets]
    assert grids == [{3}, {3, 4}] and words == [{3}, {4}]
    assert [decoder.group_size for decoder in decoders] == [32, 64]
    assert all(word in sentinel.CONDITION_NOTE for word in ("grid", "kernel", "word", "g32", "Arm B-350"))


def test_the_anchor_is_served_from_its_staged_pack_and_marlin_is_packed_in_the_job(tmp_path, monkeypatch):
    assert sentinel.STAGED_PACKS == {"affine_w3": (
        "tmp_22f/arm_b_affine_w3_ple_int8_packed",
        "58372df6d7079e6615b09bac7f1b7c3f1bf38bbdee85f6aecf106f31405a52ef",
    )}  # fmt: skip
    seen = {}

    def fetched(step, plan, model_dir, out):
        seen.update(step=step, plan=plan, model_dir=model_dir)
        return {"passed": True, "verify": {"served_decoder_linear_sha256": "d" * 64}}

    monkeypatch.setattr(bench, "_fetch_packed", fetched)
    record = sentinel.obtain_model("affine_w3", "arm_b_affine_w3_ple_int8", tmp_path, tmp_path, tmp_path / "src")
    assert seen["step"]["packed"].endswith("/tmp_22f/arm_b_affine_w3_ple_int8_packed")
    assert seen["plan"] == {"packed_sha256": bench.ARM_B_AFFINE_PACKED_SHA256}
    assert seen["model_dir"] == tmp_path / "arm_b_affine_w3_ple_int8"
    assert record["served_decoder_linear_sha256"] == "d" * 64
    monkeypatch.setattr(bench, "_fetch_packed", lambda *a: {"passed": False, "verify": {}})
    with pytest.raises(RuntimeError, match="failed its checks"):
        sentinel.obtain_model("affine_w3", "arm_b_affine_w3_ple_int8", tmp_path, tmp_path, tmp_path / "src")
    ran = []

    class Done:
        returncode = 0

    def packer(command, check):
        ran.append(command)
        (tmp_path / "arm_b_marlin_ple_int8.pack.json").write_text('{"served_decoder_linear_sha256": "e"}')
        return Done()

    monkeypatch.setattr(sentinel.subprocess, "run", packer)
    marlin = sentinel.obtain_model("marlin_w4", "arm_b_marlin_ple_int8", tmp_path, tmp_path, tmp_path / "src")
    assert marlin["served_decoder_linear_sha256"] == "e" and "pack" in ran[0] and str(tmp_path / "src") in ran[0]


@needs_frozen_queue
def test_job_fits_its_cap_and_is_a_dry_run_by_default(capsys, monkeypatch):
    bundle = sentinel.sentinel_bundle()
    assert bundles.worst_case_dollars(bundle) == pytest.approx(80 * 2.75 / 60)
    assert bundles.worst_case_dollars(bundle) <= sentinel.HF_CAP_DOLLARS
    assert bundle.staged_bytes == 0 and bundle.flavor == "rtx-pro-6000"
    monkeypatch.setattr(bundles.jobs, "run_cli", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    assert sentinel.main(["submit", "--bucket", "user/bucket"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["submitted"] is False and "--dry-run" in printed["command"]
    assert sentinel.main(["submit", "--bucket", "user/bucket", "--spent-dollars", "1.00"]) == 2


def test_result_files_cover_every_arm_of_both_precisions():
    files = sentinel.result_files()
    assert len(files) == 1 + 2 * (1 + len(sentinel.ARMS)) and len(set(files)) == len(files)
    assert "arm_b_affine_w3_ple_int8_verify.json" in files and "arm_b_marlin_ple_int8.pack.json" in files
