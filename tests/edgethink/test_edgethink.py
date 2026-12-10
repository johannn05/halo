"""CPU tests for the Gemma EdgeThink competition additions.

Covers ``configs/competition_edgethink.yaml`` against the code, the
correctness-gated length reward and its TRL-style callables, batch-scaled
GRPO advantages, the Day-5 readiness gate, distortion-proxy sampling and the
fixed-budget frontier.
"""

from __future__ import annotations

import datetime
import json
import math
import re
from pathlib import Path

import pytest
import torch
import yaml

import evaluation
import objectives
from evaluation import (
    BUDGET_FRONTIER_DISCLOSURE,
    BUDGET_FRONTIER_METRIC_LABEL,
    BUDGET_FRONTIER_TOKENS,
    compute_budget_frontier,
    unbiased_pass_at_k,
)
from objectives import (
    CorrectnessGatedLengthRewardConfig,
    batch_normalized_grpo_advantages,
    compute_distortion_sampling_weights,
    compute_grpo_group_diagnostics,
    evaluate_day5_grpo_readiness_gate,
    make_trl_correctness_only_reward_fn,
    make_trl_efficiency_reward_fn,
    score_correctness_gated_length_reward,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _cited_path(path: str) -> Path:
    """Resolve a path cited in the frozen documents.

    The documents were frozen in the prework repository, where the configs sat
    in ``configs/``. In the Halo competition repository they live in
    ``configs/edgethink/``; every other cited path is unchanged.
    """
    if path.startswith("configs/") and not path.startswith("configs/edgethink/"):  # a later section's own path
        path = "configs/edgethink/" + path[len("configs/"):]
    return REPO_ROOT / path


with open(REPO_ROOT / "configs" / "edgethink" / "competition_edgethink.yaml", encoding="utf-8") as _handle:
    EDGETHINK = yaml.safe_load(_handle)
with open(REPO_ROOT / "configs" / "edgethink" / "protocol.yaml", encoding="utf-8") as _handle:
    PROTOCOL = yaml.safe_load(_handle)
AMENDMENT = (REPO_ROOT / "docs" / "COMPETITION_AMENDMENT_EDGETHINK.md").read_text(encoding="utf-8")

B = 2048
OPEN, CLOSE = "<|channel>thought\n", "<channel|>"


def _completion(answer="42", thought="Work it out.", closed=True, boxed=True, stop="<turn|>"):
    text = OPEN + thought
    if closed:
        text += CLOSE + (f"The answer is \\boxed{{{answer}}}." if boxed else f"The answer is {answer}.") + stop
    return text


# ---------------------------------------------------------------------------
# 1. Config parity
# ---------------------------------------------------------------------------


def test_competition_config_matches_code_and_protocol():
    reward = EDGETHINK["efficiency_reward"]
    default = CorrectnessGatedLengthRewardConfig()
    assert (reward["lam"], reward["c_max"], reward["budget_tokens"]) == (0.25, 2.0, 2048)
    assert (default.lam, default.c_max, default.budget_tokens) == (reward["lam"], reward["c_max"], reward["budget_tokens"])
    assert default.require_thinking_compliance is reward["require_thinking_compliance"] is True
    assert reward["correct_reward_range"] == [default.min_correct_reward, 1.0] == [0.50, 1.00]
    assert reward["incorrect_or_malformed_reward"] == 0.0 and reward["adaptive_primal_dual"] is False

    grpo = EDGETHINK["grpo"]
    assert grpo["scale_rewards"] == objectives.GRPO_SCALE_REWARDS == "batch"
    assert grpo["scale_rewards_std_floor"] == objectives.GRPO_STD_FLOOR == 0.05
    assert grpo["std_eps"] == objectives.GRPO_STD_EPS == 1e-4
    assert grpo["degenerate_spread"] == objectives.GRPO_DEGENERATE_SPREAD == 1e-6
    assert grpo["min_num_generations"] == objectives.GRPO_MIN_NUM_GENERATIONS == 4
    assert grpo["drop_degenerate_groups"] is True and grpo["identical_across_arms"] is True
    assert grpo["use_maxrl"] is False and grpo["use_rlrr"] is False and grpo["remove_unused_columns"] is False
    assert grpo["halo_builtin_accuracy_reward_allowed"] is False
    assert grpo["token_length_source"] == "completion_ids"
    for key in ("reward_callable", "control_reward_callable"):
        package, symbol = grpo[key].split(".")
        assert package == "objectives" and callable(getattr(objectives, symbol))
    assert grpo["grader"] == "evaluation.answers_match" and callable(evaluation.answers_match)

    gate = EDGETHINK["day5_readiness_gate"]
    assert gate["max_all_wrong_group_frac"] == objectives.DAY5_MAX_ALL_WRONG_GROUP_FRAC == 0.60
    assert gate["min_nonzero_shaped_advantage_group_frac"] == objectives.DAY5_MIN_NONZERO_SHAPED_FRAC == 0.25
    assert gate["min_valid_format_rate"] == objectives.DAY5_MIN_VALID_FORMAT_RATE == 0.75
    passing = evaluate_day5_grpo_readiness_gate(
        {"all_wrong_group_frac": 0.0, "nonzero_shaped_advantage_group_frac": 1.0, "valid_format_rate": 1.0}
    )
    assert passing["decision"] == gate["on_pass"]

    sampling = EDGETHINK["distortion_sampling"]
    assert sampling["label"] == objectives.DISTORTION_PROXY_LABEL == "quantization_distortion_proxy"
    assert sampling["high_fraction"] == sampling["uniform_fraction"] == 0.5 and sampling["high_quantile"] == 0.5
    assert sampling["is_confirmed_rollout_failure"] is False

    frontier = EDGETHINK["evaluation"]["budget_frontier"]
    assert frontier["budgets"] == list(BUDGET_FRONTIER_TOKENS) == [512, 1024, 2048, 4096, 8192]
    assert frontier["metric_label"] == BUDGET_FRONTIER_METRIC_LABEL == "correct_completion_within_token_budget"
    assert frontier["disclosure"] == BUDGET_FRONTIER_DISCLOSURE
    assert reward["budget_tokens"] in frontier["budgets"]

    # Evaluation tiers: Pass@8 only where n = 8.
    samples = EDGETHINK["evaluation"]["samples_per_problem"]
    assert EDGETHINK["evaluation"]["pass_at_8_requires_n"] == 8
    assert [arm for arm, n in samples.items() if n == 8] == ["efficiency_aware_grpo", "correctness_only_grpo"]
    assert samples["w3_lotfi_penalty"] == [2, 4] and samples["shared_qad_warmstart"] == 2
    assert {samples[a] for a in ("bf16_teacher", "official_gemma_w4_qat", "w3_ptq", "recovered_distillation")} == {4}
    assert EDGETHINK["evaluation"]["efficiency_claim_scope"] == "token_efficiency_only"

    # Layered on, and consistent with, the confirmatory protocol.
    assert EDGETHINK["confirmatory_protocol_version"] == PROTOCOL["protocol_version"] == "3.2"
    assert EDGETHINK["inherits"] == ["configs/protocol.yaml", "configs/pilot.yaml"]
    assert EDGETHINK["competition"]["halo_commit"] == PROTOCOL["schedule"]["halo_commit"]
    assert EDGETHINK["competition"]["required_training_path"] == PROTOCOL["schedule"]["competition_path"]
    assert EDGETHINK["competition"]["standalone_loop_allowed_for_competition"] is False
    assert EDGETHINK["scope"]["dev_selected_or_extra_compute_stages_are_causal_evidence"] is False
    assert EDGETHINK["distillation_policy"]["main_budget_is_matched_compute_comparison"] is False
    assert EDGETHINK["distillation_policy"]["pilot"]["archive_both_pilot_checkpoints"] is True
    schedule = EDGETHINK["schedule"]
    assert schedule["checkpoint_freeze_date"] == PROTOCOL["schedule"]["checkpoint_freeze_date"] == "2026-12-06"
    assert schedule["submission_deadline_pst"] == PROTOCOL["schedule"]["submission_deadline_pst"]
    dates = [datetime.date.fromisoformat(d) for d in (
        schedule["gates_1_to_4"][0], schedule["gates_1_to_4"][1], schedule["shared_qad_warm_start"],
        schedule["day5_readiness_gate"], schedule["checkpoint_freeze_date"],
        schedule["evaluation_and_reproduction"][0], schedule["evaluation_and_reproduction"][1],
    )]
    assert dates == sorted(dates) and gate["date"] == schedule["day5_readiness_gate"]
    assert dates[-1] < datetime.datetime.fromisoformat(schedule["submission_deadline_pst"]).date()
    tiers = EDGETHINK["compute_tiers"]
    assert (tiers["level_1"]["gpu_hours"], tiers["level_2"]["gpu_hours"], tiers["level_3"]["gpu_hours"]) == (
        [50, 100], [100, 200], [200, 400],
    )
    assert tiers["level_1"]["distillation"] == "vanilla_opd"

    # The amendment cites only symbols and files that exist, and carries the mandatory labels.
    cited = set(re.findall(r"`(evaluation|objectives)\.([A-Za-z_0-9]+)`", AMENDMENT))
    assert len(cited) >= 7
    for package, symbol in cited:
        assert hasattr({"evaluation": evaluation, "objectives": objectives}[package], symbol), symbol
    for path in set(re.findall(r"`((?:configs|docs)/[A-Za-z0-9_./]+)`", AMENDMENT)) - {"configs/locked_run.yaml"}:
        assert _cited_path(path).exists(), path
    for phrase in (
        "quantization-distortion proxy", "correct completion within token budget", "not** the accuracy of a model",
        "LACONIC-inspired", "2610.29378", "2608.13966", "2602.14468", "`7af5d7d`", "is **excluded**",
    ):
        assert phrase in AMENDMENT, phrase


# ---------------------------------------------------------------------------
# 2. Reward
# ---------------------------------------------------------------------------


def test_correctness_gated_length_reward_formula():
    good = _completion("42")

    def reward(length, text=good, gold="42", **kwargs):
        return score_correctness_gated_length_reward(text, gold, length, **kwargs)

    # No penalty up to the budget.
    for length in (1, 500, B - 1, B):
        out = reward(length)
        assert out == {
            "reward": 1.0, "is_correct": True, "valid_format": True, "token_length": length,
            "excess_ratio": 0.0, "penalty_applied": 0.0, "max_penalty_saturated": False,
        }
    # Linear hinge above it.
    half = reward(int(1.5 * B))
    assert half["reward"] == 0.875 and half["excess_ratio"] == 0.5 and half["penalty_applied"] == 0.125
    assert not half["max_penalty_saturated"]
    assert reward(B + 1)["reward"] == pytest.approx(1.0 - 0.25 / B)
    assert reward(2 * B)["reward"] == 0.75
    # The cap: reached at 3B, held beyond it.
    at_cap = reward(3 * B)
    assert at_cap["reward"] == 0.50 and at_cap["excess_ratio"] == 2.0 and at_cap["max_penalty_saturated"]
    beyond = reward(5 * B)
    assert beyond["reward"] == 0.50 and beyond["excess_ratio"] == 4.0 and beyond["penalty_applied"] == 0.50
    assert beyond["max_penalty_saturated"]
    assert reward(100 * B)["reward"] == 0.50
    assert not reward(3 * B - 1)["max_penalty_saturated"]
    # Monotone non-increasing in length, and never below the floor for a correct answer.
    values = [reward(length)["reward"] for length in range(0, 6 * B, 97)]
    assert all(a >= b for a, b in zip(values, values[1:])) and min(values) == 0.50 and max(values) == 1.0

    # Wrong answers score zero at any length; short and wrong is not better than long and wrong.
    for length in (10, B, 5 * B):
        wrong = reward(length, gold="41")
        assert wrong["reward"] == 0.0 and not wrong["is_correct"] and wrong["valid_format"]
        assert wrong["penalty_applied"] == 0.0 and not wrong["max_penalty_saturated"]
    assert reward(5 * B, gold="41")["excess_ratio"] == 4.0  # reported, not applied

    # Malformed or non-compliant completions score zero even when the right number appears.
    malformed = {
        "unclosed thought": _completion("42", closed=False),
        "boxed only in the thought": OPEN + "So \\boxed{42}." + CLOSE + "It is forty-two.<turn|>",
        "no boxed answer": _completion("42", boxed=False),
        "no thought block": "The answer is \\boxed{42}.<turn|>",
        "repeated channel markers": _completion("42") + _completion("42"),
        "empty answer": OPEN + "work" + CLOSE + "<turn|>",
        "immediate stop": "<turn|>",
        "unclosed box": OPEN + "work" + CLOSE + "\\boxed{42<turn|>",
    }
    for label, text in malformed.items():
        out = reward(100, text=text)
        assert out["reward"] == 0.0 and not out["valid_format"], label
        assert out["penalty_applied"] == 0.0, label
    assert not reward(100, gold=None)["is_correct"]

    # The grader, not string equality, decides correctness.
    assert reward(100, text=_completion("\\frac{1}{2}"), gold="0.5")["reward"] == 1.0
    assert reward(100, text=_completion("1,000"), gold="1000")["reward"] == 1.0

    # Without the thinking requirement a bare boxed answer after a closer is still needed.
    relaxed = CorrectnessGatedLengthRewardConfig(require_thinking_compliance=False)
    assert reward(100, text="stray" + CLOSE + "\\boxed{42}", config=relaxed)["reward"] == 1.0
    assert reward(100, text="stray" + CLOSE + "\\boxed{42}")["reward"] == 0.0
    assert reward(100, text="The answer is \\boxed{42}.", config=relaxed)["reward"] == 0.0

    # Other parameters.
    steep = CorrectnessGatedLengthRewardConfig(lam=0.5, c_max=1.0, budget_tokens=100)
    assert reward(150, config=steep)["reward"] == 0.75 and reward(1000, config=steep)["reward"] == 0.5
    assert steep.min_correct_reward == 0.5
    assert reward(10**6, config=CorrectnessGatedLengthRewardConfig(lam=0.0))["reward"] == 1.0
    json.dumps(reward(3000))

    for bad in (dict(lam=-0.1), dict(c_max=-1.0), dict(lam=0.6, c_max=2.0), dict(budget_tokens=0),
                dict(budget_tokens=2048.0), dict(lam=float("nan")), dict(budget_tokens=True)):
        with pytest.raises(ValueError):
            CorrectnessGatedLengthRewardConfig(**bad)
    CorrectnessGatedLengthRewardConfig(lam=0.5, c_max=2.0)  # lam * c_max == 1 is allowed
    for bad_length in (-1, 2.5, True):
        with pytest.raises(ValueError):
            reward(bad_length)
    with pytest.raises(AttributeError):
        CorrectnessGatedLengthRewardConfig().lam = 0.5  # frozen


def test_trl_reward_callables_use_completion_ids():
    pad = 0
    efficiency = make_trl_efficiency_reward_fn(pad_token_id=pad)
    control = make_trl_correctness_only_reward_fn(pad_token_id=pad)
    assert efficiency.__name__ == "correctness_gated_length_reward"
    assert control.__name__ == "correctness_only_reward"

    completions = [_completion("42"), _completion("42"), _completion("41"), _completion("42", closed=False)]
    answers = ["42", "42", "42", "42"]
    ids = [
        [7] * 1000 + [pad] * 500,  # padded to a common width
        [7] * 3072 + [pad] * 10,
        [7] * 20 + [pad] * 5000,
        [7] * 9000,
    ]
    assert efficiency(prompts=["p"] * 4, completions=completions, answer=answers, completion_ids=ids) == [
        1.0, 0.875, 0.0, 0.0,
    ]
    assert control(prompts=["p"] * 4, completions=completions, answer=answers, completion_ids=ids) == [
        1.0, 1.0, 0.0, 0.0,
    ]
    # Padding is stripped: without the pad id the padded width would be charged.
    unstripped = make_trl_efficiency_reward_fn()(completions=completions[:1], answer=answers[:1], completion_ids=ids[:1])
    assert unstripped == [1.0] and len(ids[0]) < B
    charged = make_trl_efficiency_reward_fn()(
        completions=completions[:1], answer=answers[:1], completion_ids=[[7] * 1000 + [pad] * 2072]
    )
    assert charged == [0.875]
    assert efficiency(completions=completions[:1], answer=answers[:1], completion_ids=[[7] * 1000 + [pad] * 2072]) == [1.0]

    # Positional prompts/completions, extra keyword columns and tensors of ids are accepted.
    assert efficiency(["p"], completions[:1], answer=["42"], completion_ids=torch.tensor([[7] * 30]), trainer_state=None) == [1.0]
    # Chat-format completions: the last message is the completion.
    chat = [[{"role": "assistant", "content": completions[0]}]]
    assert efficiency(completions=chat, answer=["42"], completion_ids=[[7] * 10]) == [1.0]
    assert control(completions=chat, answer=[42]) == [1.0]  # non-string answers are compared as text

    # Length source: ids first, then the tokenizer fallback, otherwise a clear error.
    by_words = make_trl_efficiency_reward_fn(token_len_fn=lambda text: 3 * B)
    assert by_words(completions=completions[:1], answer=["42"]) == [0.50]
    assert by_words(completions=completions[:1], answer=["42"], completion_ids=[[7] * 10]) == [1.0]
    with pytest.raises(ValueError, match="completion_ids nor token_len_fn"):
        efficiency(completions=completions, answer=answers)
    assert control(completions=completions, answer=answers) == [1.0, 1.0, 0.0, 0.0]  # needs no length

    # A trainer that decodes with special tokens skipped strips the channel
    # markers; rebuilding the text from the ids keeps the format check valid.
    raw = {tuple([7] * 10): completions[0], tuple([8] * 10): completions[2]}
    stripped = ["Work it out.The answer is \\boxed{42}.", "Work it out.The answer is \\boxed{41}."]
    id_rows = [[7] * 10 + [pad] * 3, [8] * 10]
    assert efficiency(completions=stripped, answer=["42", "42"], completion_ids=id_rows) == [0.0, 0.0]
    decoding = make_trl_efficiency_reward_fn(pad_token_id=pad, decode_fn=lambda row: raw[tuple(row)])
    assert decoding(completions=stripped, answer=["42", "42"], completion_ids=id_rows) == [1.0, 0.0]
    decoding_control = make_trl_correctness_only_reward_fn(pad_token_id=pad, decode_fn=lambda row: raw[tuple(row)])
    assert decoding_control(completions=stripped, answer=["42", "42"], completion_ids=id_rows) == [1.0, 0.0]

    # Missing or misaligned columns fail loudly.
    with pytest.raises(ValueError, match="remove_unused_columns"):
        efficiency(completions=completions, completion_ids=ids)
    with pytest.raises(ValueError):
        efficiency(completions=completions, answer=answers[:3], completion_ids=ids)
    with pytest.raises(ValueError):
        efficiency(completions=completions, answer=answers, completion_ids=ids[:3])
    with pytest.raises(ValueError):
        efficiency(answer=answers, completion_ids=ids)
    with pytest.raises(TypeError):
        control(completions=[42], answer=["42"])

    # The two arms agree wherever no length penalty applies and differ only by it.
    for length in (10, B, 2 * B, 4 * B):
        row = [[7] * length]
        e = efficiency(completions=completions[:1], answer=["42"], completion_ids=row)[0]
        c = control(completions=completions[:1], answer=["42"], completion_ids=row)[0]
        assert c == 1.0 and (e == c) == (length <= B) and 0.5 <= e <= c


# ---------------------------------------------------------------------------
# 3. Advantages
# ---------------------------------------------------------------------------


def _reference_batch_advantages(rewards, group_size, std_floor, std_eps):
    """The batch-scaled formula, written out directly."""
    values = torch.as_tensor(rewards, dtype=torch.float32)
    grouped = values.view(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True).expand_as(grouped).flatten()
    std = values.std() if values.numel() > 1 else torch.zeros(())
    return (values - mean) / (std.clamp_min(std_floor) + std_eps)


def test_batch_scaled_advantages_are_stable_on_tight_groups(record_metric):
    good, wrong = _completion("42"), _completion("41")

    def rewards_for(lengths, texts):
        return [score_correctness_gated_length_reward(t, "42", n)["reward"] for t, n in zip(texts, lengths)]

    tight = rewards_for([1900, 2000, 2050, 2052], [good] * 4)  # all correct, lengths within 152 tokens
    mixed = rewards_for([900, 800, 4000, 700], [good, wrong, good, wrong])
    all_wrong = rewards_for([40, 3000, 9000, 15], [wrong] * 4)  # very short and very long wrong answers
    assert tight[:2] == [1.0, 1.0] and tight[2] == pytest.approx(1 - 0.25 * 2 / B) and tight[3] == pytest.approx(1 - 0.25 * 4 / B)
    assert all_wrong == [0.0] * 4

    rewards = tight + mixed + all_wrong
    out = batch_normalized_grpo_advantages(rewards, 4)
    adv = out["advantages"].view(3, 4)
    assert out["num_groups"] == 3 and out["group_size"] == 4 and out["scale_rewards"] == "batch"
    assert torch.allclose(out["advantages"], _reference_batch_advantages(rewards, 4, 0.05, 1e-4), atol=0, rtol=0)
    assert out["divisor"] == pytest.approx(max(out["batch_std"], 0.05) + 1e-4)
    assert not out["std_floor_active"]

    # All-wrong group: exactly zero advantage for every member, short or long.
    assert adv[2].eq(0.0).all()
    assert out["degenerate_groups"].tolist() == [False, False, True]
    assert out["degenerate_group_frac"] == pytest.approx(1 / 3)
    # No wrong answer anywhere has a positive advantage.
    wrong_mask = torch.tensor([r == 0.0 for r in rewards])
    assert (out["advantages"][wrong_mask] <= 0).all()
    # The mixed group carries the signal.
    assert adv[1].abs().max() > 0.5 and adv[1][0] > 0 > adv[1][1]
    assert adv.sum(dim=1).abs().max() < 1e-5  # centered per group

    # Tight all-correct group: batch scaling keeps its advantages small...
    tight_max = adv[0].abs().max().item()
    assert tight_max < 0.05
    # ...while per-group standardization stretches the same four-decimal
    # differences to full scale.
    tight_tensor = torch.tensor(tight, dtype=torch.float64)
    naive = (tight_tensor - tight_tensor.mean()) / tight_tensor.std()
    assert naive.abs().max().item() > 1.0
    assert naive.abs().max().item() > 1000 * tight_max
    record_metric("edgethink tight-group max |advantage|, batch-scaled", tight_max)
    record_metric("edgethink tight-group max |advantage|, per-group std", naive.abs().max().item())

    # A batch of only tight groups: the floor, not the tiny batch std, sets the scale.
    floored = batch_normalized_grpo_advantages(tight * 3, 4)
    assert floored["std_floor_active"] and floored["batch_std"] < 0.05
    assert floored["divisor"] == pytest.approx(0.05 + 1e-4)
    assert floored["advantages"].abs().max().item() < 0.05
    unfloored = batch_normalized_grpo_advantages(tight * 3, 4, std_floor=0.0)
    assert unfloored["advantages"].abs().max().item() > 20 * floored["advantages"].abs().max().item()

    # Dropping degenerate groups changes the mask only.
    dropped = batch_normalized_grpo_advantages(rewards, 4, drop_degenerate_groups=True)
    assert torch.equal(dropped["advantages"], out["advantages"]) and dropped["batch_std"] == out["batch_std"]
    assert dropped["keep_mask"].view(3, 4).all(dim=1).tolist() == [True, True, False]
    assert out["keep_mask"].all()
    # Near-equal rewards within 1e-6 are degenerate; just outside are not.
    assert batch_normalized_grpo_advantages([0.5, 0.5 + 5e-7, 0.0, 1.0], 2)["degenerate_groups"].tolist() == [True, False]
    assert batch_normalized_grpo_advantages([0.5, 0.5 + 1e-5, 0.0, 1.0], 2)["degenerate_groups"].tolist() == [False, False]

    # Edge cases.
    single = batch_normalized_grpo_advantages([0.7], 1)
    assert single["advantages"].tolist() == [0.0] and single["batch_std"] == 0.0
    all_same = batch_normalized_grpo_advantages([1.0] * 8, 4)
    assert all_same["advantages"].eq(0).all() and all_same["degenerate_group_frac"] == 1.0
    for bad in (dict(rewards=[1.0, 0.0, 1.0], group_size=2), dict(rewards=[], group_size=2),
                dict(rewards=[1.0, float("nan")], group_size=2), dict(rewards=[1.0, 0.0], group_size=0),
                dict(rewards=[1.0, 0.0], group_size=2, std_floor=-0.1)):
        with pytest.raises(ValueError):
            batch_normalized_grpo_advantages(**bad)


# ---------------------------------------------------------------------------
# 4. Diagnostics, readiness gate, sampling weights
# ---------------------------------------------------------------------------


def _scored_groups(groups):
    """Score ``[(text, length, truncated), ...]`` groups against gold answer 42."""
    fields = {name: [] for name in ("reward", "is_correct", "valid_format", "token_length", "max_penalty_saturated")}
    truncated = []
    for group in groups:
        scores = [score_correctness_gated_length_reward(text, "42", length) for text, length, _ in group]
        for name in fields:
            fields[name].append([score[name] for score in scores])
        truncated.append([flag for _, _, flag in group])
    return fields, truncated


def test_group_diagnostics_and_day5_readiness_gate():
    good, wrong = _completion("42"), _completion("41")
    cut = _completion("42", closed=False)  # ran out of budget inside the thought
    groups = [
        [(good, 500, False), (good, 600, False), (good, 700, False), (good, 800, False)],  # all correct, no penalty
        [(good, 500, False), (good, 3072, False), (good, 6144, False), (good, 9000, False)],  # all correct, shaped
        [(good, 500, False), (wrong, 400, False), (wrong, 300, False), (cut, 4096, True)],  # mixed
        [(wrong, 50, False), (wrong, 60, False), ("<turn|>", 1, False), (cut, 4096, True)],  # all wrong
    ]
    fields, truncated = _scored_groups(groups)
    diag = compute_grpo_group_diagnostics(
        fields["reward"], fields["is_correct"], fields["valid_format"], fields["token_length"], truncated,
        max_penalty_saturated=fields["max_penalty_saturated"],
    )
    json.dumps(diag)
    assert (diag["num_groups"], diag["group_size"], diag["num_completions"]) == (4, 4, 16)
    assert diag["all_correct_group_frac"] == 0.5 and diag["mixed_correctness_group_frac"] == 0.25
    assert diag["all_wrong_group_frac"] == 0.25
    assert diag["all_correct_group_frac"] + diag["mixed_correctness_group_frac"] + diag["all_wrong_group_frac"] == 1.0
    # Group 0 is all correct with identical rewards (no signal); group 1 is separated by length alone.
    assert diag["nonzero_shaped_advantage_group_frac"] == 0.5
    assert diag["accuracy"] == 9 / 16
    assert diag["valid_format_rate"] == 13 / 16  # two truncated thoughts and one immediate stop are invalid
    assert diag["truncation_rate"] == 2 / 16
    assert diag["premature_eos_rate"] == 1 / 16  # the immediate stop; truncated completions are not premature
    assert diag["max_penalty_saturation_rate"] == 2 / 9  # 6144 and 9000 tokens among the nine rewarded
    assert diag["mean_reward"] == pytest.approx(sum(sum(row) for row in fields["reward"]) / 16)

    # Flat inputs with a group size give the same result.
    flat = compute_grpo_group_diagnostics(
        *(sum(fields[name], []) for name in ("reward", "is_correct", "valid_format", "token_length")),
        sum(truncated, []), group_size=4, max_penalty_saturated=sum(fields["max_penalty_saturated"], []),
    )
    assert flat == diag
    # Under the correctness-only reward the length-separated group goes silent.
    binary = [[1.0 if c else 0.0 for c in row] for row in fields["is_correct"]]
    control = compute_grpo_group_diagnostics(
        binary, fields["is_correct"], fields["valid_format"], fields["token_length"], truncated
    )
    assert control["nonzero_shaped_advantage_group_frac"] == 0.25 == control["mixed_correctness_group_frac"]
    assert math.isnan(control["max_penalty_saturation_rate"])
    # A short but valid completion counts as premature only below the floor.
    short = compute_grpo_group_diagnostics([[1.0, 1.0]], [[True, True]], [[True, True]], [[8, 40]], [[False, False]])
    assert short["premature_eos_rate"] == 0.5
    lenient = compute_grpo_group_diagnostics(
        [[1.0, 1.0]], [[True, True]], [[True, True]], [[8, 40]], [[False, False]], min_completion_tokens=4
    )
    assert lenient["premature_eos_rate"] == 0.0
    with pytest.raises(ValueError):
        compute_grpo_group_diagnostics([[1.0, 0.0]], [[True, False]], [[True, True]], [[5, 5, 5]], [[False, False]])
    with pytest.raises(ValueError):
        compute_grpo_group_diagnostics([1.0, 0.0, 1.0], [1, 0, 1], [1, 1, 1], [5, 5, 5], [0, 0, 0], group_size=2)

    # --- readiness gate ---
    gate = evaluate_day5_grpo_readiness_gate(diag)
    json.dumps(gate)
    assert gate["ready"] and gate["failed_checks"] == []  # 13/16 = 0.8125 >= 0.75, the amended floor
    gate = evaluate_day5_grpo_readiness_gate(diag, min_valid_format_rate=0.85)  # the pre-registered floor
    assert not gate["ready"] and gate["decision"] == "continue_distillation_or_adjust_prompts"
    assert gate["failed_checks"] == ["valid_format_rate"]  # 0.8125 < 0.85
    assert gate["checks"] == {
        "all_wrong_group_frac": True, "nonzero_shaped_advantage_group_frac": True, "valid_format_rate": False,
    }

    def decide(all_wrong, nonzero, valid, **kwargs):
        return evaluate_day5_grpo_readiness_gate(
            {"all_wrong_group_frac": all_wrong, "nonzero_shaped_advantage_group_frac": nonzero, "valid_format_rate": valid},
            **kwargs,
        )

    ready = decide(0.40, 0.50, 0.92)
    assert ready["ready"] and ready["decision"] == "launch_grpo" and ready["failed_checks"] == []
    assert decide(0.60, 0.25, 0.75)["ready"]  # all three thresholds are inclusive
    assert decide(0.6001, 0.25, 0.75)["failed_checks"] == ["all_wrong_group_frac"]
    assert decide(0.60, 0.2499, 0.75)["failed_checks"] == ["nonzero_shaped_advantage_group_frac"]
    assert decide(0.60, 0.25, 0.7499)["failed_checks"] == ["valid_format_rate"]
    dead = decide(0.95, 0.05, 0.50)
    assert not dead["ready"] and len(dead["failed_checks"]) == 3
    assert not decide(float("nan"), 0.5, 0.9)["ready"] and not decide(0.1, float("nan"), 0.9)["ready"]
    assert decide(0.70, 0.50, 0.92, max_all_wrong_group_frac=0.75)["ready"]
    assert ready["thresholds"] == {
        "max_all_wrong_group_frac": 0.60, "min_nonzero_shaped_frac": 0.25, "min_valid_format_rate": 0.75,
    }


def test_distortion_sampling_weights_mix_high_and_uniform():
    scores = [0.10, 0.90, 0.30, 0.70, 0.20, 0.80, 0.40, 0.60]
    out = compute_distortion_sampling_weights(scores)
    probabilities = out["probabilities"]
    assert out["label"] == "quantization_distortion_proxy"
    assert probabilities.sum().item() == 1.0 and (probabilities > 0).all()
    assert out["mixture"] == {"high_distortion": 0.5, "uniform": 0.5}
    assert out["num_traces"] == 8 and out["num_high_distortion"] == 4 and out["threshold"] == pytest.approx(0.5)
    assert out["high_distortion_mask"].tolist() == [False, True, False, True, False, True, False, True]
    # Exact mixture: 0.5 / 4 from the high stratum plus 0.5 / 8 uniform.
    assert probabilities[out["high_distortion_mask"]].tolist() == [0.1875] * 4
    assert probabilities[~out["high_distortion_mask"]].tolist() == [0.0625] * 4
    assert out["high_stratum_total_mass"] == 0.75 == 0.5 + 0.5 * 4 / 8
    # Subtracting the uniform component leaves exactly half the mass, all of it on the high stratum.
    residual = probabilities - 0.5 / 8
    assert residual.sum().item() == pytest.approx(0.5) and residual[~out["high_distortion_mask"]].abs().max() == 0

    # Sampling follows the weights.
    draws = torch.multinomial(probabilities, 200_000, replacement=True, generator=torch.Generator().manual_seed(0))
    frequency = torch.bincount(draws, minlength=8).double() / 200_000
    assert (frequency - probabilities).abs().max().item() < 5e-3

    # Other mixtures and degenerate inputs.
    assert compute_distortion_sampling_weights(scores, high_fraction=0.0)["probabilities"].tolist() == [0.125] * 8
    only_high = compute_distortion_sampling_weights(scores, high_fraction=1.0)["probabilities"]
    assert only_high[out["high_distortion_mask"]].tolist() == [0.25] * 4 and only_high.sum().item() == 1.0
    top = compute_distortion_sampling_weights(scores, high_quantile=0.75)
    assert top["num_high_distortion"] == 2 and top["probabilities"].sum().item() == pytest.approx(1.0)
    ties = compute_distortion_sampling_weights([0.3] * 5)
    assert ties["num_high_distortion"] == 5 and ties["probabilities"].tolist() == pytest.approx([0.2] * 5)
    assert compute_distortion_sampling_weights([0.4])["probabilities"].tolist() == [1.0]
    odd = compute_distortion_sampling_weights(torch.rand(2501, generator=torch.Generator().manual_seed(1)))
    assert odd["probabilities"].sum().item() == pytest.approx(1.0, abs=1e-12)
    for bad in (dict(trace_mean_distortions=[]), dict(trace_mean_distortions=[0.1, float("nan")]),
                dict(trace_mean_distortions=scores, high_fraction=1.5),
                dict(trace_mean_distortions=scores, high_quantile=-0.1)):
        with pytest.raises(ValueError):
            compute_distortion_sampling_weights(**bad)


# ---------------------------------------------------------------------------
# 5. Fixed-budget frontier
# ---------------------------------------------------------------------------


def test_budget_frontier_values_monotonicity_and_labels(record_metric):
    correct = torch.tensor(
        [
            [1, 1, 1, 0],  # solved at 400, 900 and 3000 tokens
            [1, 0, 0, 0],  # solved once, at 5000 tokens
            [0, 0, 0, 0],  # never solved
            [1, 1, 1, 1],  # always solved, between 100 and 10000 tokens
        ]
    )
    tokens = torch.tensor(
        [
            [400, 900, 3000, 200],
            [5000, 100, 100, 100],
            [50, 60, 70, 80],
            [100, 2048, 8192, 10000],
        ]
    )
    out = compute_budget_frontier(correct, tokens, k=2)
    json.dumps(out)
    assert out["metric_label"] == "correct_completion_within_token_budget"
    assert out["disclosure"] == "derived from archived natural completions; not budget-prompted generation"
    assert out["budgets"] == [512, 1024, 2048, 4096, 8192] and out["k"] == 2
    assert (out["num_problems"], out["samples_per_problem"], out["num_resamples"]) == (4, 4, 0)
    assert out["baseline_samples_per_problem"] is None
    assert out["unbounded_correct_rate"] == 8 / 16

    # Solved-within-budget counts per problem, budget by budget (a budget is inclusive).
    counts = {512: [1, 0, 0, 1], 1024: [2, 0, 0, 1], 2048: [2, 0, 0, 2], 4096: [3, 0, 0, 2], 8192: [3, 1, 0, 3]}
    for entry in out["frontier"]:
        c = counts[entry["budget_tokens"]]
        assert entry["within_budget_correct_rate"] == sum(c) / 16
        assert entry["pass_at_1"] == entry["within_budget_correct_rate"]
        assert entry["pass_at_k"] == pytest.approx(sum(unbiased_pass_at_k(4, x, 2) for x in c) / 4)
        assert "delta_within_budget" not in entry
    rates = [entry["within_budget_correct_rate"] for entry in out["frontier"]]
    passes = [entry["pass_at_k"] for entry in out["frontier"]]
    assert rates == sorted(rates) and passes == sorted(passes)
    assert rates[-1] < out["unbounded_correct_rate"]  # one correct completion needs more than 8192 tokens
    assert rates == [2 / 16, 3 / 16, 4 / 16, 5 / 16, 7 / 16]

    # k = 1 reports no separate Pass@k; Pass@k needs n >= k.
    assert all("pass_at_k" not in entry for entry in compute_budget_frontier(correct, tokens)["frontier"])
    with pytest.raises(ValueError, match="Pass@8"):
        compute_budget_frontier(correct, tokens, k=8)
    full = compute_budget_frontier(correct, tokens, k=4)["frontier"]
    assert [entry["pass_at_k"] for entry in full] == [0.5, 0.5, 0.5, 0.5, 0.75]  # at least one solved

    # --- paired comparison with a baseline arm on synthetic data ---
    gen = torch.Generator().manual_seed(0)
    num = 300
    solve = torch.rand(num, generator=gen) * 0.9
    shared = torch.rand(num, 8, generator=gen)
    arm_correct = shared < solve.unsqueeze(1)
    base_correct = arm_correct.clone()  # same answers, longer completions
    arm_tokens = torch.randint(300, 2500, (num, 8), generator=gen)
    base_tokens = arm_tokens * 2
    paired = compute_budget_frontier(
        arm_correct, arm_tokens, k=8, baseline_correct=base_correct, baseline_tokens=base_tokens,
        num_resamples=2000, seed=0,
    )
    assert paired["baseline_samples_per_problem"] == 8 and paired["num_resamples"] == 2000
    previous = -1.0
    for entry in paired["frontier"]:
        assert entry["within_budget_correct_rate"] >= previous
        previous = entry["within_budget_correct_rate"]
        delta = entry["delta_within_budget"]
        assert delta == pytest.approx(entry["within_budget_correct_rate"] - entry["baseline_within_budget_correct_rate"])
        assert entry["delta_within_budget_ci_low"] <= delta <= entry["delta_within_budget_ci_high"]
        assert entry["delta_within_budget_pp"] == pytest.approx(100 * delta)
        assert entry["delta_within_budget_pp_ci_low"] == pytest.approx(100 * entry["delta_within_budget_ci_low"])
        assert entry["delta_pass_at_k_ci_low"] <= entry["delta_pass_at_k"] <= entry["delta_pass_at_k_ci_high"]
        assert delta >= 0  # the shorter arm is never behind at any budget
    by_budget = {entry["budget_tokens"]: entry for entry in paired["frontier"]}
    # Mid budgets separate the arms; a budget that fits both shows no difference.
    assert by_budget[2048]["delta_within_budget_ci_low"] > 0
    assert by_budget[8192]["delta_within_budget"] == 0.0
    assert by_budget[8192]["delta_within_budget_ci_low"] == by_budget[8192]["delta_within_budget_ci_high"] == 0.0
    assert by_budget[8192]["within_budget_correct_rate"] == paired["unbounded_correct_rate"]
    record_metric("edgethink frontier delta pp at 2048 tokens", by_budget[2048]["delta_within_budget_pp"])
    record_metric("edgethink frontier delta pp CI low at 2048 tokens", by_budget[2048]["delta_within_budget_pp_ci_low"])

    # Deterministic for a seed; a baseline with fewer samples is allowed when k permits.
    again = compute_budget_frontier(
        arm_correct, arm_tokens, k=8, baseline_correct=base_correct, baseline_tokens=base_tokens,
        num_resamples=2000, seed=0,
    )
    assert again == paired
    fewer = compute_budget_frontier(
        arm_correct, arm_tokens, k=4, baseline_correct=base_correct[:, :4], baseline_tokens=base_tokens[:, :4],
        num_resamples=200,
    )
    assert fewer["baseline_samples_per_problem"] == 4 and fewer["samples_per_problem"] == 8
    with pytest.raises(ValueError, match="baseline samples"):
        compute_budget_frontier(
            arm_correct, arm_tokens, k=8, baseline_correct=base_correct[:, :4], baseline_tokens=base_tokens[:, :4],
        )

    # A different problem set, a lone baseline argument and bad budgets are refused.
    for bad in (
        dict(baseline_correct=base_correct[:10], baseline_tokens=base_tokens[:10]),
        dict(baseline_correct=base_correct),
        dict(budgets=[1024, 512]),
        dict(budgets=[]),
        dict(budgets=[0, 512]),
        dict(k=0),
    ):
        with pytest.raises(ValueError):
            compute_budget_frontier(arm_correct, arm_tokens, **bad)
    with pytest.raises(ValueError):
        compute_budget_frontier(arm_correct, arm_tokens[:, :4])
    custom = compute_budget_frontier(correct, tokens, budgets=[100, 10_000])
    assert [entry["within_budget_correct_rate"] for entry in custom["frontier"]] == [1 / 16, 8 / 16]
