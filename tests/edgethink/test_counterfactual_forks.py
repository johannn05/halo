"""CPU tests of the counterfactual forks: the sample of problems, the eligibility rules in order, the bins and the
matched control, the branch requests token for token, the grades, and the paired statistics with their intervals."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import counterfactual_forks as forks_module  # noqa: E402
import modal_train_eval as client  # noqa: E402
import offline_generation as generation  # noqa: E402
from evaluation.gemma4_tokenizer import LocalGemma4Tokenizer  # noqa: E402

BOXED = "\\boxed{"
THOUGHT = "<|channel>thought\nwork<channel|>"


class _PieceTokenizer:
    """Token ``i`` decodes to ``pieces[i]``, or to one letter when it has no piece."""

    def __init__(self, pieces: dict[int, str] | None = None) -> None:
        self.pieces = pieces or {}

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(self.pieces.get(int(token), "x") for token in ids)

    def encode(self, text: str) -> list[int]:
        return [ord(character) for character in text]


def _pool(answers: list[str]) -> list[dict]:
    return [
        {
            "id": f"train_math/{index}/s0", "group": f"train_math/{index}", "prompt": f"<bos>problem {index}",
            "prompt_tokens": len(f"<bos>problem {index}"), "problem": f"problem {index}", "answer": answer,
        }
        for index, answer in enumerate(answers)
    ]  # fmt: skip


def _rows(lengths: list[int], prompt: int = 3) -> list[dict]:
    """Rows whose sampled tokens are 1000, 1001, ... after a prompt of ``prompt`` tokens."""
    return [
        {"id": f"p{index}", "input_ids": [7] * prompt + list(range(1000, 1000 + length)),
         "spans": [[prompt, prompt + length]]}
        for index, length in enumerate(lengths)
    ]  # fmt: skip


def _fields(rows: list[dict]) -> dict[str, torch.Tensor]:
    """Scorer fields in which the master and the student both prefer the sampled token everywhere."""
    tokens = torch.tensor([token for row in rows for token in row["input_ids"][row["spans"][0][0]:]])
    row_of = torch.tensor([index for index, row in enumerate(rows) for _ in range(row["spans"][0][1] - 3)])
    fields = {
        "row": row_of.to(torch.int32),
        "token": tokens.to(torch.int32),
        "argmax_master": tokens.to(torch.int32).clone(),
        "argmax_student": tokens.to(torch.int32).clone(),
        "js_master_student": torch.zeros(len(tokens)),
    }
    return fields | {key: torch.zeros(len(tokens)) for key in forks_module.FORK_FIELDS}


def _fork(problem: str, t: int, s: float, **features: float) -> dict:
    base = {key: 0.0 for key in forks_module.MATCH_FEATURES}
    return {"problem": problem, "t": t, "s": s, "sampled_token": 1, "master_token": 2, **base, **features}


def test_a_gold_answer_is_verifiable_when_the_symbolic_grader_parses_it():
    for gold in ("15", "\\frac{30}{11}", "0.87", "\\frac{10}{\\sqrt{3}}"):
        assert forks_module.gold_is_verifiable(gold), gold
    for gold in ("1:2", "0 < x \\le 2", "\\text{(E)},", "556_{(8)}"):
        assert not forks_module.gold_is_verifiable(gold), gold


def test_the_sample_is_seeded_keeps_verifiable_gold_only_and_carries_the_prompt_tokens():
    pool = _pool(["1:2" if index % 3 == 0 else str(index) for index in range(30)])
    tokenizer = _PieceTokenizer()
    first = forks_module.sample_requests(pool, tokenizer, count=10, seed=5)
    again = forks_module.sample_requests(list(reversed(pool)), tokenizer, count=10, seed=5)
    assert first == again  # the pool's order does not enter
    assert first != forks_module.sample_requests(pool, tokenizer, count=10, seed=6)
    assert len({request["id"] for request in first}) == 10
    assert all(request["answer"] != "1:2" for request in first)
    for index, request in enumerate(first):
        assert request["prompt_ids"] == [ord(character) for character in request["prompt_text"]]
        assert request["prompt"] == request["prompt_ids"]  # the server reads the ids the scorer reads
        assert request["prompt_tokens"] == len(request["prompt_ids"])
        assert request["max_tokens"] == 8192
        assert request["seed"] == generation.request_seed(forks_module.REQUEST_SEED, index) < 2**31
        assert request["id"] == "counterfactual/" + request["source_id"].rsplit("/", 1)[0]


def test_the_sample_refuses_a_small_pool_and_a_prompt_of_another_length():
    pool = _pool([str(index) for index in range(5)])
    with pytest.raises(ValueError, match="5 problems of the pool have a verifiable gold answer, 6 are asked"):
        forks_module.sample_requests(pool, _PieceTokenizer(), count=6)
    pool[2]["prompt_tokens"] += 1
    with pytest.raises(ValueError, match="train_math/2/s0: .* prompt tokens, the pool recorded"):
        forks_module.sample_requests(pool, _PieceTokenizer(), count=5)


def test_the_boxed_token_is_the_one_that_opens_the_last_boxed_answer():
    pieces = {0: "The ", 1: "answer \\bo", 2: "xed{", 3: "4", 4: "} and ", 5: "\\", 6: "boxed{", 7: "42}", 8: "."}
    tokenizer = _PieceTokenizer(pieces)
    assert forks_module.boxed_token_index(tokenizer, [0, 1, 2, 3, 4, 5, 6, 7, 8]) == 5
    assert forks_module.boxed_token_index(tokenizer, [0, 1, 2, 3, 4]) == 1  # the opener starts inside token 1
    assert forks_module.boxed_token_index(tokenizer, [5, 6, 7]) == 0
    assert forks_module.boxed_token_index(tokenizer, [6, 7]) is None
    assert forks_module.boxed_token_index(tokenizer, [0, 3, 4, 8]) is None
    assert forks_module.boxed_token_index(tokenizer, []) is None


def test_the_boxed_token_search_agrees_with_reading_every_prefix():
    generator = random.Random(3)
    pieces = {0: "a", 1: "bc", 2: "\\", 3: "boxed{", 4: "\\boxed{", 5: "}", 6: "", 7: "\\box", 8: "ed{"}
    tokenizer = _PieceTokenizer(pieces)
    met = 0
    for _ in range(300):
        ids = [generator.randrange(9) for _ in range(generator.randrange(1, 40))]
        text = tokenizer.decode(ids)
        offset = text.rfind(BOXED)
        expected = None
        if offset >= 0:
            expected = next(k for k in range(len(ids)) if len(tokenizer.decode(ids[: k + 1])) > offset)
            met += 1
        assert forks_module.boxed_token_index(tokenizer, ids) == expected
    assert met > 100


def test_the_boxed_token_of_archived_completions_decodes_to_the_boxed_answer():
    try:
        tokenizer = LocalGemma4Tokenizer.from_pretrained(local_files_only=True)
    except Exception as error:  # the tokenizer files are read from the local cache only
        pytest.skip(f"the Gemma 4 tokenizer is not in the local cache: {error}")
    archive = REPO_ROOT / "artifacts" / "gate4" / "qad_g64_v4_runC" / "completions.jsonl"
    if not archive.exists():
        pytest.skip("Run C's archived completions are not on this machine")
    checked = 0
    with open(archive, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if not record["id"].startswith("dev_math::") or BOXED not in record["text"]:
                continue
            ids = record["token_ids"]
            index = forks_module.boxed_token_index(tokenizer, ids)
            before, through = tokenizer.decode(ids[:index]), tokenizer.decode(ids[: index + 1])
            offset = record["text"].rfind(BOXED)
            assert len(before) <= offset < len(through)
            assert BOXED not in tokenizer.decode(ids[index + 1:])  # no later token opens another boxed answer
            checked += 1
            if checked == 40:
                break
    assert checked == 40


def test_eligibility_applies_its_rules_in_order_and_counts_each():
    rows = _rows([100, 80])
    fields = _fields(rows)

    def disagree(row: int, t: int, master: int, student: int = 5, s: float = 0.1) -> None:
        position = t if row == 0 else 100 + t
        fields["argmax_master"][position], fields["argmax_student"][position] = master, student
        fields["js_master_student"][position] = s
        fields["entropy_master"][position] = 1.5
        fields["logp_master_alt"][position] = -0.25

    disagree(0, 15, 2000)  # among the first 16 tokens
    disagree(0, 16, 2001, s=0.2)  # the first eligible position
    disagree(0, 67, 2002, s=0.3)  # the last one before the last 32 tokens
    disagree(0, 68, 2003)  # among the last 32 tokens
    disagree(0, 50, 1050)  # the master prefers the sampled token
    disagree(0, 40, 106)  # the master prefers a stop token
    disagree(1, 30, 2004, s=0.4)
    disagree(1, 39, 2005)  # at the token that opens the boxed answer
    disagree(1, 45, 2006)  # after it
    disagree(1, 79, 2007)  # in the last tokens, which is counted before the boxed answer
    found, counts = forks_module.eligible_forks(rows, fields, [None, 39])
    assert [(fork["problem"], fork["t"]) for fork in found] == [("p0", 16), ("p0", 67), ("p1", 30)]
    assert counts == {
        "scored_positions": 180,
        "master_and_student_prefer_different_tokens": 10,
        "removed": {
            "in_the_first_tokens": 1, "in_the_last_tokens": 2, "at_or_after_the_last_boxed_answer": 2,
            "master_prefers_the_sampled_token": 1, "master_prefers_a_stop_token": 1,
        },
        "eligible": 3,
    }  # fmt: skip
    fork = found[1]
    assert fork["sampled_token"] == 1067 and fork["master_token"] == 2002 and fork["student_token"] == 5
    assert fork["s"] == pytest.approx(0.3) and fork["completion_tokens"] == 100
    assert fork["relative_position"] == pytest.approx(0.67)
    assert fork["entropy_master"] == 1.5 and fork["logp_master_alt"] == -0.25
    assert found[2]["relative_position"] == pytest.approx(30 / 80)


def test_eligibility_refuses_positions_that_are_not_the_rows_completions():
    rows = _rows([40, 40])
    fields = _fields(rows)
    fields["token"][50] = 9
    with pytest.raises(ValueError, match="row p1: the scored positions are not its 40 sampled tokens"):
        forks_module.eligible_forks(rows, fields, [None, None])
    shorter = {key: value[:70] for key, value in _fields(rows).items()}
    with pytest.raises(ValueError, match="row p1"):
        forks_module.eligible_forks(rows, shorter, [None, None])


def test_the_bins_are_quantiles_over_all_forks_and_the_control_is_the_nearest_lower_fork():
    found = [
        _fork("a", 20, 0.9, entropy_master=2.0, relative_position=0.5),
        _fork("a", 30, 0.05, entropy_master=0.0, relative_position=0.5),
        _fork("a", 40, 0.10, entropy_master=1.9, relative_position=0.5),  # the nearest lower-s fork of a
        _fork("a", 50, 0.70, entropy_master=2.0, relative_position=0.5),  # between the cutoffs: never a control
        _fork("b", 25, 0.8, entropy_master=1.0),
        _fork("b", 35, 0.15, entropy_master=1.0),
        _fork("b", 45, 0.15, entropy_master=1.0),  # as near as the fork before it: the earlier one is taken
        _fork("c", 22, 0.95),  # no lower-s fork
        _fork("d", 22, 0.01),  # no high-s fork
        _fork("d", 23, 0.60),
        _fork("d", 24, 0.60),
        _fork("d", 26, 0.60),
    ]
    selection = forks_module.select_pairs(found, ["a", "b", "c", "d", "e"])
    s = torch.tensor([fork["s"] for fork in found], dtype=torch.float64)
    assert selection["cutoffs"] == {
        "high_s_at_or_above": float(torch.quantile(s, 0.75)), "lower_s_at_or_below": float(torch.quantile(s, 0.50)),
    }  # fmt: skip
    assert selection["eligible_by_bin"] == {"high_s": 3, "lower_s": 8, "between": 1}
    assert selection["excluded"] == {"c": "no_lower_s_fork", "d": "no_high_s_fork", "e": "no_eligible_fork"}
    pairs = {pair["problem"]: pair for pair in selection["pairs"]}
    assert list(pairs) == ["a", "b"]
    assert (pairs["a"]["high_s"]["t"], pairs["a"]["lower_s"]["t"]) == (20, 40)
    assert (pairs["b"]["high_s"]["t"], pairs["b"]["lower_s"]["t"]) == (25, 35)
    assert pairs["a"]["eligible_forks"] == {"all": 4, "high_s": 1, "lower_s": 2}
    spread = torch.tensor([fork["entropy_master"] for fork in found], dtype=torch.float64).std(unbiased=False)
    assert pairs["a"]["match"]["distance"] == pytest.approx(0.1 / float(spread))
    assert pairs["a"]["match"]["high_minus_lower"]["s"] == pytest.approx(0.8)
    assert pairs["a"]["match"]["high_minus_lower"]["entropy_master"] == pytest.approx(0.1)
    assert selection["feature_scale"]["logp_master_alt"] == 1.0  # a constant feature is left unscaled


def test_the_high_fork_is_drawn_with_the_problems_own_seed():
    found = [_fork("a", t, 0.9) for t in range(20, 60)] + [_fork("a", t, 0.1) for t in range(60, 150)]
    first = forks_module.select_pairs(found, ["a"], seed=1)["pairs"][0]
    assert first == forks_module.select_pairs(list(reversed(found)), ["a"], seed=1)["pairs"][0]
    drawn = {forks_module.select_pairs(found, ["a"], seed=seed)["pairs"][0]["high_s"]["t"] for seed in range(30)}
    assert len(drawn) > 5 and drawn <= set(range(20, 60))
    renamed = [{**fork, "problem": "b"} for fork in found]
    assert first["high_s"]["t"] == random.Random("1:a").choice(sorted(range(20, 60)))
    assert forks_module.select_pairs(renamed, ["b"], seed=1)["pairs"][0]["high_s"]["t"] == random.Random(
        "1:b"
    ).choice(sorted(range(20, 60)))


def test_no_fork_is_its_own_control_when_the_cutoffs_meet():
    alone = forks_module.select_pairs([_fork("a", 20, 0.5)], ["a"])
    assert alone["pairs"] == [] and alone["excluded"] == {"a": "no_lower_s_fork"}
    equal = [_fork("a", 20, 0.5), _fork("a", 30, 0.5), _fork("b", 25, 0.5)]
    selection = forks_module.select_pairs(equal, ["a", "b"])
    assert selection["pairs"] == [] and selection["eligible_by_bin"] == {"high_s": 3, "lower_s": 0, "between": 0}
    mostly = [_fork("a", t, 0.5) for t in range(20, 29)] + [_fork("a", 40, 0.1)]
    pair = forks_module.select_pairs(mostly, ["a"])["pairs"][0]  # both cutoffs are 0.5
    assert pair["lower_s"]["t"] == 40 and pair["high_s"]["t"] != 40


def test_token_id_prompts_pass_through_the_servers_client_unchanged():
    request = {"id": "p::high_s::orig_w3", "prompt": [2, 9, 9, 320], "prompt_tokens": 4, "max_tokens": 8171, "seed": 5}
    body = client.completion_body(request)
    assert body["prompt"] == [2, 9, 9, 320] and body["max_tokens"] == 8171 and body["seed"] == 5
    assert body["add_special_tokens"] is False and body["return_token_ids"] is True
    payload = {"choices": [{"text": "x", "finish_reason": "stop", "token_ids": [7, 106]}],
               "usage": {"prompt_tokens": 4, "completion_tokens": 2}}  # fmt: skip
    record = client.completion_record(request, payload, 0.5)
    assert record["prompt_tokens_match"] is True and record["token_ids"] == [7, 106] and not record["truncated"]
    assert client.completion_record(request, {**payload, "usage": {"prompt_tokens": 5}}, 0.5)[
        "prompt_tokens_match"
    ] is False


def test_selection_without_forks_excludes_every_problem():
    selection = forks_module.select_pairs([], ["a", "b"])
    assert selection == {"cutoffs": None, "pairs": [], "excluded": {"a": "no_eligible_fork", "b": "no_eligible_fork"}}


def test_match_quality_reports_both_arms_and_the_scaled_difference():
    pairs = [
        {"high_s": _fork("a", 1, 0.9, entropy_master=2.0), "lower_s": _fork("a", 2, 0.1, entropy_master=1.0),
         "match": {"distance": 0.5}},
        {"high_s": _fork("b", 1, 0.7, entropy_master=1.0), "lower_s": _fork("b", 2, 0.1, entropy_master=2.0),
         "match": {"distance": 1.5}},
    ]  # fmt: skip
    scale = {key: 2.0 for key in forks_module.MATCH_FEATURES}
    quality = forks_module.match_quality(pairs, scale)
    assert quality["s"]["mean_high_s"] == pytest.approx(0.8) and quality["s"]["mean_lower_s"] == pytest.approx(0.1)
    assert quality["s"]["standardized_mean_difference"] is None
    assert quality["entropy_master"]["standardized_mean_difference"] == 0.0
    assert quality["entropy_master"]["mean_absolute_difference"] == 1.0
    assert quality["mean_distance"] == 1.0


def test_branch_requests_are_the_prefix_and_the_forced_token_with_one_seed_per_fork():
    requests = [
        {"id": "p0", "prompt_ids": [2, 9, 9], "answer": "1"},
        {"id": "p1", "prompt_ids": [2, 8], "answer": "2"},
    ]
    completions = {"p0": {"token_ids": list(range(100, 200))}, "p1": {"token_ids": list(range(300, 400))}}
    pairs = [
        {"problem": "p1",
         "high_s": {"t": 20, "sampled_token": 320, "master_token": 77},
         "lower_s": {"t": 50, "sampled_token": 350, "master_token": 88}},
    ]  # fmt: skip
    out = forks_module.branch_requests(requests, completions, pairs)
    assert [request["id"] for request in out] == [
        "p1::high_s::orig_w3", "p1::high_s::master_alt", "p1::lower_s::orig_w3", "p1::lower_s::master_alt",
    ]  # fmt: skip
    high_orig, high_alt, lower_orig, lower_alt = out
    assert high_orig["prompt"] == [2, 8, *range(300, 320), 320]  # the trajectory itself through the fork
    assert high_alt["prompt"] == [2, 8, *range(300, 320), 77]
    assert lower_alt["prompt"] == [2, 8, *range(300, 350), 88]
    assert all(request["prompt_tokens"] == len(request["prompt"]) for request in out)
    assert high_orig["max_tokens"] == high_alt["max_tokens"] == 8192 - 21
    assert lower_orig["max_tokens"] == 8192 - 51
    seed = forks_module.REQUEST_SEED + 1
    assert high_orig["seed"] == high_alt["seed"] == generation.request_seed(seed, 1, 0)
    assert lower_orig["seed"] == lower_alt["seed"] == generation.request_seed(seed, 1, 1)
    assert high_orig["seed"] != lower_orig["seed"] and lower_orig["seed"] < 2**31
    assert all("answer" not in request and "problem" in request for request in out)
    assert (high_alt["fork_t"], high_alt["forced_token"], high_alt["arm"], high_alt["branch"]) == (
        20, 77, "high_s", "master_alt",
    )  # fmt: skip


def test_the_completion_text_drops_one_trailing_stop_token_only():
    tokenizer = _PieceTokenizer({1: "<eos>", 106: "<turn|>", 5: "a", 6: "b"})
    assert forks_module.completion_text(tokenizer, [5, 6, 106]) == "ab"
    assert forks_module.completion_text(tokenizer, [5, 106, 1]) == "a<turn|>"
    assert forks_module.completion_text(tokenizer, [5, 106, 6]) == "a<turn|>b"
    assert forks_module.completion_text(tokenizer, []) == ""


def test_grades_follow_the_frozen_scorer_and_the_relaxed_reading():
    boxed = THOUGHT + "The answer is " + BOXED + "42}"
    assert forks_module.grade(boxed, "42", False) == {"strict": True, "relaxed": True, "boxed": True}
    assert forks_module.grade(boxed, "41", False) == {"strict": False, "relaxed": False, "boxed": True}
    stated = THOUGHT + "The answer is **42**."
    assert forks_module.grade(stated, "42", False) == {"strict": False, "relaxed": True, "boxed": False}
    assert forks_module.grade(stated, "42", True) == {"strict": False, "relaxed": False, "boxed": False}
    in_thought = "<|channel>thought\nwork " + BOXED + "42}"
    assert forks_module.grade(in_thought, "42", True) == {"strict": False, "relaxed": False, "boxed": False}


def _outcomes(a, b, tokens_a=None, tokens_b=None, truncated_a=None, truncated_b=None) -> dict[str, torch.Tensor]:
    zeros = [0.0] * len(a)
    values = {
        "correct_orig_w3": a, "correct_master_alt": b, "tokens_orig_w3": tokens_a or zeros,
        "tokens_master_alt": tokens_b or zeros, "truncated_orig_w3": truncated_a or zeros,
        "truncated_master_alt": truncated_b or zeros,
    }  # fmt: skip
    return {key: torch.tensor(value, dtype=torch.float64) for key, value in values.items()}


def test_arm_statistics_by_hand():
    statistics = forks_module.arm_statistics(
        _outcomes(
            [1, 1, 0, 0, 0], [1, 0, 1, 1, 0], tokens_a=[100, 200, 300, 400, 500], tokens_b=[110, 100, 300, 500, 8192],
            truncated_a=[0, 0, 0, 0, 0], truncated_b=[0, 0, 0, 0, 1],
        )
    )  # fmt: skip
    expected = {
        "accuracy_orig_w3": 0.4, "accuracy_master_alt": 0.6, "net_accuracy_change": 0.2, "rescue_share": 0.4,
        "harm_share": 0.2, "rescue_rate_of_wrong": 2 / 3, "harm_rate_of_right": 0.5,
        "mean_total_tokens_orig_w3": 300.0, "mean_total_tokens_master_alt": 1840.4,
        "total_tokens_change": 1540.4, "truncation_rate_orig_w3": 0.0, "truncation_rate_master_alt": 0.2,
    }  # fmt: skip
    assert set(statistics) == set(expected)
    for key, value in expected.items():
        assert float(statistics[key]) == pytest.approx(value), key
    none_wrong = forks_module.arm_statistics(_outcomes([1, 1], [1, 0]))
    assert math.isnan(float(none_wrong["rescue_rate_of_wrong"])) and float(none_wrong["harm_rate_of_right"]) == 0.5


def test_the_bootstrap_resamples_problems_for_both_arms_at_once():
    generator = random.Random(0)
    a = [float(generator.random() < 0.5) for _ in range(40)]
    b = [float(generator.random() < 0.7) for _ in range(40)]
    c = [float(generator.random() < 0.5) for _ in range(40)]
    arms = {"high_s": _outcomes(a, b), "lower_s": _outcomes(a, c)}
    report = forks_module.clustered_bootstrap(arms, draws=400, seed=11)
    assert report == forks_module.clustered_bootstrap(arms, draws=400, seed=11)
    assert report["problems"] == 40 and report["draws"] == 400

    picks = torch.randint(40, (400, 40), generator=torch.Generator().manual_seed(11))
    net = {
        name: torch.stack([
            arms[name]["correct_master_alt"][draw].mean() - arms[name]["correct_orig_w3"][draw].mean()
            for draw in picks
        ])
        for name in arms
    }  # fmt: skip
    quantiles = torch.tensor([0.025, 0.975], dtype=torch.float64)
    for name in arms:
        block = report[name]["net_accuracy_change"]
        assert block["value"] == pytest.approx(sum(arms[name]["correct_master_alt"].tolist()) / 40 - sum(a) / 40)
        assert block["ci95"] == pytest.approx(torch.quantile(net[name], quantiles).tolist())
        assert block["ci95"][0] <= block["value"] <= block["ci95"][1]
    difference = report["high_s_minus_lower_s"]["net_accuracy_change"]
    assert difference["value"] == pytest.approx((sum(b) - sum(c)) / 40)
    assert difference["ci95"] == pytest.approx(torch.quantile(net["high_s"] - net["lower_s"], quantiles).tolist())

    same = forks_module.clustered_bootstrap({"high_s": _outcomes(a, b), "lower_s": _outcomes(a, b)}, draws=200)
    for key, block in same["high_s_minus_lower_s"].items():
        if block["value"] is not None:
            assert block["value"] == 0.0 and block["ci95"] == [0.0, 0.0], key


def test_an_undefined_rate_is_reported_as_missing_with_its_undefined_draws():
    arms = {"high_s": _outcomes([1, 1, 1], [1, 0, 1]), "lower_s": _outcomes([1, 0, 1], [1, 1, 1])}
    report = forks_module.clustered_bootstrap(arms, draws=300, seed=2)
    block = report["high_s"]["rescue_rate_of_wrong"]
    assert block == {"value": None, "ci95": [None, None], "undefined_draws": 300}
    partly = report["lower_s"]["rescue_rate_of_wrong"]
    assert partly["value"] == 1.0 and 0 < partly["undefined_draws"] < 300 and partly["ci95"] == [1.0, 1.0]


def _report_case():
    """Two problems. Tokens 10..: letters; 20 opens the thought, 21 closes it, 30+n boxes the answer n."""
    pieces = {20: "<|channel>thought\nwork", 21: "<channel|>", 106: "<turn|>", 31: BOXED + "1}", 32: BOXED + "2}",
              33: BOXED + "3}"}  # fmt: skip
    tokenizer = _PieceTokenizer(pieces)
    requests = [{"id": "p0", "answer": "1"}, {"id": "p1", "answer": "2"}]
    completions = {
        "p0": {"id": "p0", "token_ids": [20, 10, 11, 12, 21, 33, 106], "truncated": False,
               "text": "<|channel>thought\nworkxxx<channel|>" + BOXED + "3}"},
        "p1": {"id": "p1", "token_ids": [20, 10, 11, 12, 21, 32, 106], "truncated": False, "text": "another text"},
    }  # fmt: skip
    selection = {
        "pairs": [
            {"problem": "p0", "high_s": {"t": 2, "s": 0.5, "sampled_token": 11, "master_token": 15},
             "lower_s": {"t": 3, "s": 0.1, "sampled_token": 12, "master_token": 16}},
            {"problem": "p1", "high_s": {"t": 1, "s": 0.4, "sampled_token": 10, "master_token": 17},
             "lower_s": {"t": 2, "s": 0.2, "sampled_token": 11, "master_token": 18}},
        ],
        "excluded": {"p2": "no_high_s_fork", "p3": "no_high_s_fork", "p4": "no_eligible_fork"},
    }  # fmt: skip

    def branch(tokens: list[int], truncated: bool = False) -> dict:
        return {"token_ids": tokens, "truncated": truncated}

    branches = {
        "p0::high_s::orig_w3": branch([12, 21, 33, 106]),  # wrong again
        "p0::high_s::master_alt": branch([21, 31, 106]),  # rescued
        "p0::lower_s::orig_w3": branch([21, 31, 106]),  # right
        "p0::lower_s::master_alt": branch([21, 31, 106]),  # right
        "p1::high_s::orig_w3": branch([11, 12, 21, 32, 106]),  # right
        "p1::high_s::master_alt": branch([11, 12, 13], truncated=True),  # harmed, and cut off
        "p1::lower_s::orig_w3": branch([21, 33, 106]),  # wrong
        "p1::lower_s::master_alt": branch([21, 33, 106]),  # wrong
    }
    return requests, completions, selection, branches, tokenizer


def test_the_report_grades_prefix_forced_token_and_continuation_together():
    requests, completions, selection, branches, tokenizer = _report_case()
    report = forks_module.build_report(requests, completions, selection, branches, tokenizer, draws=200)
    assert report["grader"] == "sympy" and report["problems"] == 2 and report["pairs"] == 2
    assert report["baseline"]["accuracy"] == 0.5 and report["baseline"]["mean_tokens"] == 7.0
    assert report["baseline"]["decoded_text_differs_from_the_servers"] == 1
    assert report["excluded"] == {"no_high_s_fork": 2, "no_eligible_fork": 1}
    first, second = report["per_pair"]
    assert first["high_s"]["orig_w3"] == {"strict": False, "relaxed": False, "boxed": True, "tokens": 7,
                                          "truncated": False}  # fmt: skip
    assert first["high_s"]["master_alt"]["strict"] is True and first["high_s"]["master_alt"]["tokens"] == 6
    assert first["lower_s"]["orig_w3"]["tokens"] == 7 and first["lower_s"]["master_alt"]["strict"] is True
    assert second["high_s"]["master_alt"] == {"strict": False, "relaxed": False, "boxed": False, "tokens": 5,
                                              "truncated": True}  # fmt: skip
    assert report["orig_w3_grade_equals_the_baselines"] == {"high_s": 2, "lower_s": 0}
    high, lower = report["strict"]["high_s"], report["strict"]["lower_s"]
    assert high["rescue_share"]["value"] == 0.5 and high["harm_share"]["value"] == 0.5
    assert high["net_accuracy_change"]["value"] == 0.0 and high["truncation_rate_master_alt"]["value"] == 0.5
    assert high["total_tokens_change"]["value"] == pytest.approx(((6 - 7) + (5 - 7)) / 2)
    assert lower["rescue_share"]["value"] == 0.0 and lower["accuracy_orig_w3"]["value"] == 0.5
    assert report["strict"]["high_s_minus_lower_s"]["rescue_share"]["value"] == 0.5
    table = forks_module.markdown(report)
    assert "| 2 problems, one pair per arm | high-s | matched lower-s | high-s minus lower-s |" in table
    assert "| rescue share | 50.0% [" in table and "| total tokens change | -2 [" in table


def test_the_report_refuses_a_missing_or_failed_branch():
    requests, completions, selection, branches, tokenizer = _report_case()
    failed = {**branches, "p1::lower_s::orig_w3": {"error": "timeout"}}
    with pytest.raises(ValueError, match="p1::lower_s::orig_w3 has no usable continuation"):
        forks_module.build_report(requests, completions, selection, failed, tokenizer, draws=50)
    del branches["p0::high_s::master_alt"]
    with pytest.raises(ValueError, match="p0::high_s::master_alt has no usable continuation"):
        forks_module.build_report(requests, completions, selection, branches, tokenizer, draws=50)


def test_select_reads_no_gold_answer_and_report_closes_the_loop(tmp_path, monkeypatch, capsys):
    pieces = {20: "<|channel>thought\nwork", 21: "<channel|>", 106: "<turn|>", 31: BOXED + "1}"}
    monkeypatch.setattr(
        forks_module.LocalGemma4Tokenizer, "from_pretrained", lambda **_: _PieceTokenizer(pieces)
    )
    sampled = [20, *range(1000, 1100), 21, 31, 106]
    requests = [
        {"id": f"p{index}", "prompt_ids": [2, 3], "prompt_tokens": 2, "answer": "1"} for index in range(3)
    ]
    completions = [
        {"id": f"p{index}", "token_ids": sampled, "prompt_tokens": 2, "truncated": False, "text": ""}
        for index in range(3)
    ]
    count = len(sampled)
    tokens = torch.tensor(sampled * 3, dtype=torch.int32)
    fields = {
        "row": torch.arange(3, dtype=torch.int32).repeat_interleave(count),
        "token": tokens,
        "argmax_master": tokens.clone(),
        "argmax_student": tokens.clone(),
        "js_master_student": torch.zeros(len(tokens)),
        **{key: torch.zeros(len(tokens)) for key in forks_module.FORK_FIELDS},
    }
    for row in range(3):
        for t, s in ((30, 0.9), (40, 0.01), (50, 0.02), (60, 0.03)):
            fields["argmax_master"][row * count + t] = 5000 + t
            fields["js_master_student"][row * count + t] = s
    torch.save(fields, tmp_path / "positions.pt")
    generation.write_jsonl(tmp_path / "completions.jsonl", completions)

    def select(answer: str, out: str) -> tuple[str, str]:
        generation.write_jsonl(tmp_path / "requests.jsonl", [{**request, "answer": answer} for request in requests])
        arguments = ["select", "--requests", str(tmp_path / "requests.jsonl"), "--completions",
                     str(tmp_path / "completions.jsonl"), "--positions", str(tmp_path / "positions.pt"),
                     "--out-dir", str(tmp_path / out)]  # fmt: skip
        assert forks_module.main(arguments) == 0
        return tuple((tmp_path / out / name).read_text(encoding="utf-8") for name in ("forks.json",
                                                                                         "branch_requests.jsonl"))

    first, second = select("1", "one"), select("another answer", "two")
    assert first == second
    selection = json.loads(first[0])
    assert selection["counts"]["eligible"] == 12 and len(selection["pairs"]) == 3
    assert selection["rules"]["high_s_quantile"] == 0.75 and selection["branch_requests"] == 12
    assert {pair["high_s"]["t"] for pair in selection["pairs"]} == {30}
    assert selection["match_quality"]["s"]["mean_high_s"] == pytest.approx(0.9)
    branch_rows = [json.loads(line) for line in first[1].splitlines()]
    assert len(branch_rows) == 12 and all("answer" not in row for row in branch_rows)

    branches = [
        {"id": row["id"], "token_ids": [21, 31, 106], "truncated": False, "prompt_tokens": row["prompt_tokens"]}
        for row in branch_rows
    ]
    generation.write_jsonl(tmp_path / "branches.jsonl", branches)
    capsys.readouterr()
    arguments = ["report", "--requests", str(tmp_path / "requests.jsonl"), "--completions",
                 str(tmp_path / "completions.jsonl"), "--forks", str(tmp_path / "two" / "forks.json"),
                 "--branches", str(tmp_path / "branches.jsonl"), "--out", str(tmp_path / "report.json")]  # fmt: skip
    assert forks_module.main(arguments) == 0
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["pairs"] == 3 and report["baseline"]["accuracy"] == 0.0  # graded against "another answer"
    assert (tmp_path / "report.md").exists() and "rescue share" in capsys.readouterr().out
