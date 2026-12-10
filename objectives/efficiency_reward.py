"""Correctness-gated length reward and GRPO diagnostics for the competition sprint.

Implements the reinforcement-learning pieces of
``docs/COMPETITION_AMENDMENT_EDGETHINK.md``. They belong to the Dec 1-10
competition sprint and are not part of the confirmatory protocol in
``docs/preregistration.md``.

The reward is stateless. A completion scores above zero only if its final
answer is correct and well formed; among such completions, tokens beyond a
budget ``B`` cost a bounded linear penalty:

    r = 1 - lam * min(max(0, (L - B) / B), c_max)    if correct and valid
    r = 0                                            otherwise

With the defaults (``lam = 0.25``, ``c_max = 2``, ``B = 2048``) a correct
answer scores in ``[0.50, 1.00]``. Length never earns reward by itself: a
short wrong answer scores exactly what a long wrong answer scores. The shape
is inspired by length-aware RL such as LACONIC (arXiv:2602.14468) but has a
fixed coefficient; it is not the adaptive primal-dual method of that paper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import torch
from torch import Tensor

from evaluation.parsing import (
    DEFAULT_TRAILING_SPECIAL_TOKENS,
    answers_match,
    extract_boxed_answer,
    parse_gemma4_thinking,
)

DEFAULT_LENGTH_PENALTY_LAMBDA = 0.25
DEFAULT_LENGTH_PENALTY_CAP = 2.0
DEFAULT_LENGTH_BUDGET_TOKENS = 2048

GRPO_SCALE_REWARDS = "batch"
GRPO_STD_FLOOR = 0.05
GRPO_STD_EPS = 1e-4
GRPO_DEGENERATE_SPREAD = 1e-6
GRPO_MIN_NUM_GENERATIONS = 4

DAY5_MAX_ALL_WRONG_GROUP_FRAC = 0.60
DAY5_MIN_NONZERO_SHAPED_FRAC = 0.25
DAY5_MIN_VALID_FORMAT_RATE = 0.75  # amendment section 10: the BF16 teacher itself formats 82.0 to 83.3%
DEFAULT_MIN_COMPLETION_TOKENS = 16

DISTORTION_PROXY_LABEL = "quantization_distortion_proxy"
DEFAULT_HIGH_DISTORTION_FRACTION = 0.5
DEFAULT_HIGH_DISTORTION_QUANTILE = 0.5


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorrectnessGatedLengthRewardConfig:
    """Parameters of the correctness-gated length reward.

    ``lam * c_max`` is the largest penalty a correct answer can receive and
    must not exceed 1, so a correct answer never scores below an incorrect
    one. With ``require_thinking_compliance`` the completion must also follow
    the thinking format (one closed thought block, then the answer).
    """

    lam: float = DEFAULT_LENGTH_PENALTY_LAMBDA
    c_max: float = DEFAULT_LENGTH_PENALTY_CAP
    budget_tokens: int = DEFAULT_LENGTH_BUDGET_TOKENS
    require_thinking_compliance: bool = True

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lam) and self.lam >= 0):
            raise ValueError(f"lam must be finite and >= 0, got {self.lam!r}")
        if not (math.isfinite(self.c_max) and self.c_max >= 0):
            raise ValueError(f"c_max must be finite and >= 0, got {self.c_max!r}")
        if self.lam * self.c_max > 1.0:
            raise ValueError(
                f"lam * c_max = {self.lam * self.c_max} exceeds 1: a correct answer could score below an incorrect one"
            )
        if isinstance(self.budget_tokens, bool) or not isinstance(self.budget_tokens, int) or self.budget_tokens < 1:
            raise ValueError(f"budget_tokens must be an integer >= 1, got {self.budget_tokens!r}")

    @property
    def min_correct_reward(self) -> float:
        """Reward of a correct answer at or beyond the penalty cap."""
        return 1.0 - self.lam * self.c_max


def score_correctness_gated_length_reward(
    raw_text: str,
    gold_answer: Optional[str],
    token_length: int,
    *,
    config: CorrectnessGatedLengthRewardConfig = CorrectnessGatedLengthRewardConfig(),
    trailing_special_tokens: Sequence[str] = DEFAULT_TRAILING_SPECIAL_TOKENS,
) -> dict[str, Any]:
    """Score one completion.

    ``raw_text`` is the completion decoded with ``skip_special_tokens=False``
    and ``token_length`` its number of generated tokens. The final answer is
    the last ``\\boxed{...}`` after the thought closer; a boxed expression
    inside the thought does not count. The format is valid when such an
    answer exists and, if required, the thinking format is compliant.

    ``excess_ratio`` is ``max(0, (L - B) / B)`` before the cap, reported for
    every completion. ``penalty_applied`` is the amount subtracted from 1 and
    is zero unless the completion is correct and valid.
    ``max_penalty_saturated`` marks a rewarded completion whose penalty is at
    its maximum (``excess_ratio >= c_max``).
    """
    if isinstance(token_length, bool) or int(token_length) != token_length or token_length < 0:
        raise ValueError(f"token_length must be a non-negative integer, got {token_length!r}")
    token_length = int(token_length)

    parsed = parse_gemma4_thinking(raw_text, trailing_special_tokens)
    extracted = extract_boxed_answer(parsed.answer_text) if parsed.answer_text else None
    valid_format = extracted is not None and (parsed.compliant or not config.require_thinking_compliance)
    is_correct = answers_match(extracted, gold_answer)

    excess_ratio = max(0.0, (token_length - config.budget_tokens) / config.budget_tokens)
    rewarded = is_correct and valid_format
    penalty = config.lam * min(excess_ratio, config.c_max) if rewarded else 0.0
    return {
        "reward": 1.0 - penalty if rewarded else 0.0,
        "is_correct": is_correct,
        "valid_format": valid_format,
        "token_length": token_length,
        "excess_ratio": excess_ratio,
        "penalty_applied": penalty,
        "max_penalty_saturated": rewarded and excess_ratio >= config.c_max,
    }


# ---------------------------------------------------------------------------
# TRL-compatible reward functions
# ---------------------------------------------------------------------------


def _completion_text(completion: Any) -> str:
    """Text of a completion given as a string or as a list of chat messages."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Sequence):
        return str(completion[-1]["content"]) if completion else ""
    raise TypeError(f"completion must be a string or a list of messages, got {type(completion).__name__}")


def _strip_padding(token_ids: Sequence[int], pad_token_id: Optional[int]) -> list[int]:
    ids = [int(token_id) for token_id in token_ids]
    if pad_token_id is None:
        return ids
    return [token_id for token_id in ids if token_id != pad_token_id]


def _build_reward_fn(
    name: str,
    config: CorrectnessGatedLengthRewardConfig,
    needs_length: bool,
    pad_token_id: Optional[int],
    token_len_fn: Optional[Callable[[str], int]],
    decode_fn: Optional[Callable[[Sequence[int]], str]],
    trailing_special_tokens: Sequence[str],
) -> Callable[..., list[float]]:
    def reward_fn(
        prompts: Any = None,
        completions: Optional[Sequence[Any]] = None,
        answer: Optional[Sequence[Any]] = None,
        completion_ids: Optional[Sequence[Sequence[int]]] = None,
        **kwargs: Any,
    ) -> list[float]:
        if completions is None:
            raise ValueError(f"{name}: completions were not passed to the reward function")
        if answer is None:
            raise ValueError(
                f"{name}: the 'answer' column did not reach the reward function; "
                "set remove_unused_columns to false so dataset columns are forwarded"
            )
        if len(answer) != len(completions):
            raise ValueError(f"{name}: {len(completions)} completions but {len(answer)} answers")
        if completion_ids is not None and len(completion_ids) != len(completions):
            raise ValueError(f"{name}: {len(completions)} completions but {len(completion_ids)} completion_ids rows")
        if needs_length and completion_ids is None and token_len_fn is None:
            raise ValueError(
                f"{name}: token lengths are needed but neither completion_ids nor token_len_fn is available"
            )

        rewards = []
        for index, completion in enumerate(completions):
            ids = None if completion_ids is None else _strip_padding(completion_ids[index], pad_token_id)
            text = decode_fn(ids) if (decode_fn is not None and ids is not None) else _completion_text(completion)
            if not needs_length:
                length = 0
            elif ids is not None:
                length = len(ids)
            else:
                length = int(token_len_fn(text))
            gold = None if answer[index] is None else str(answer[index])
            score = score_correctness_gated_length_reward(
                text, gold, length, config=config, trailing_special_tokens=trailing_special_tokens
            )
            rewards.append(float(score["reward"]))
        return rewards

    reward_fn.__name__ = name
    return reward_fn


def make_trl_efficiency_reward_fn(
    config: CorrectnessGatedLengthRewardConfig = CorrectnessGatedLengthRewardConfig(),
    *,
    pad_token_id: Optional[int] = None,
    token_len_fn: Optional[Callable[[str], int]] = None,
    decode_fn: Optional[Callable[[Sequence[int]], str]] = None,
    trailing_special_tokens: Sequence[str] = DEFAULT_TRAILING_SPECIAL_TOKENS,
) -> Callable[..., list[float]]:
    """Reward function ``fn(prompts, completions, answer, completion_ids, **kwargs)``.

    The signature is the one TRL's GRPO trainer calls. The exact token length
    of each completion is taken from ``completion_ids`` (after removing
    ``pad_token_id``); without ids it falls back to ``token_len_fn(text)``,
    and raises when neither is available.

    ``decode_fn(ids)`` should decode with ``skip_special_tokens=False``. When
    it and ``completion_ids`` are given, the text is rebuilt from the ids
    instead of read from ``completions``: a trainer that decodes completions
    with special tokens skipped would remove the channel markers the format
    check depends on, and every completion would then score zero.
    """
    return _build_reward_fn(
        "correctness_gated_length_reward", config, True, pad_token_id, token_len_fn, decode_fn, trailing_special_tokens
    )


def make_trl_correctness_only_reward_fn(
    *,
    require_thinking_compliance: bool = True,
    pad_token_id: Optional[int] = None,
    decode_fn: Optional[Callable[[Sequence[int]], str]] = None,
    trailing_special_tokens: Sequence[str] = DEFAULT_TRAILING_SPECIAL_TOKENS,
) -> Callable[..., list[float]]:
    """Control reward: 1 for a correct, well-formed answer and 0 otherwise.

    Identical to the efficiency reward with the length penalty switched off,
    including the parser, the grader and the format requirement, so the two
    GRPO arms differ in the length term only.
    """
    config = CorrectnessGatedLengthRewardConfig(
        lam=0.0, require_thinking_compliance=require_thinking_compliance
    )
    return _build_reward_fn(
        "correctness_only_reward", config, False, pad_token_id, None, decode_fn, trailing_special_tokens
    )


# ---------------------------------------------------------------------------
# Batch-scaled group-relative advantages
# ---------------------------------------------------------------------------


def _as_groups(values: Any, group_size: Optional[int], dtype: torch.dtype) -> Tensor:
    """``values`` as ``[num_groups, group_size]``."""
    tensor = torch.as_tensor(values).to(dtype)
    if tensor.ndim == 2 and group_size is None:
        return tensor
    if group_size is None or group_size < 1:
        raise ValueError("group_size is required for flat inputs and must be at least 1")
    flat = tensor.reshape(-1)
    if flat.numel() == 0 or flat.numel() % group_size != 0:
        raise ValueError(f"{flat.numel()} values cannot be split into groups of {group_size}")
    return flat.view(-1, group_size)


def batch_normalized_grpo_advantages(
    rewards: Any,
    group_size: int,
    *,
    std_floor: float = GRPO_STD_FLOOR,
    std_eps: float = GRPO_STD_EPS,
    drop_degenerate_groups: bool = False,
) -> dict[str, Any]:
    """Group-relative advantages with one batch-wide scale.

    ``advantage = (reward - group_mean) / (max(batch_std, std_floor) + std_eps)``
    where ``batch_std`` is the unbiased standard deviation of all rewards in
    the batch. This reproduces Halo's ``group_relative_advantages(...,
    scale_rewards="batch", std_floor=std_floor)`` for a batch in which every
    completion is scorable. Dividing by one batch-wide scale, floored, keeps a
    group of near-identical rewards from being stretched to full-scale
    advantages, which per-group standardization does.

    A group whose rewards span at most ``1e-6`` is degenerate: its advantages
    are zero up to that spread and carry no gradient. With
    ``drop_degenerate_groups`` those groups are marked in ``keep_mask`` so
    their tokens can be removed from the loss normalizer; the advantages
    themselves and the batch scale are unchanged, as in Halo.

    ``rewards`` is flat, with each group's ``group_size`` completions
    adjacent. Returns flat ``advantages`` and ``keep_mask`` in the same
    order, plus the per-group and batch statistics.
    """
    if std_floor < 0 or std_eps < 0 or not math.isfinite(std_floor) or not math.isfinite(std_eps):
        raise ValueError("std_floor and std_eps must be finite and non-negative")
    grouped = _as_groups(rewards, group_size, torch.float32)
    if not bool(torch.isfinite(grouped).all()):
        raise ValueError("rewards must be finite")
    flat = grouped.reshape(-1)

    group_mean = grouped.mean(dim=1, keepdim=True)
    batch_std = flat.std() if flat.numel() > 1 else torch.zeros(())
    divisor = batch_std.clamp_min(std_floor) + std_eps
    advantages = (grouped - group_mean) / divisor

    spread = grouped.max(dim=1).values - grouped.min(dim=1).values
    degenerate = spread <= GRPO_DEGENERATE_SPREAD
    keep = torch.ones_like(grouped, dtype=torch.bool)
    if drop_degenerate_groups:
        keep = keep & ~degenerate.unsqueeze(1)
    return {
        "advantages": advantages.reshape(-1),
        "keep_mask": keep.reshape(-1),
        "group_means": group_mean.squeeze(1),
        "degenerate_groups": degenerate,
        "degenerate_group_frac": degenerate.float().mean().item(),
        "batch_std": batch_std.item(),
        "divisor": divisor.item(),
        "std_floor_active": bool(batch_std < std_floor),
        "num_groups": grouped.shape[0],
        "group_size": grouped.shape[1],
        "scale_rewards": GRPO_SCALE_REWARDS,
        "drop_degenerate_groups": drop_degenerate_groups,
    }


# ---------------------------------------------------------------------------
# Learning-signal diagnostics and the Day-5 readiness gate
# ---------------------------------------------------------------------------


def compute_grpo_group_diagnostics(
    rewards: Any,
    is_correct: Any,
    valid_format: Any,
    token_lengths: Any,
    truncated: Any,
    *,
    group_size: Optional[int] = None,
    max_penalty_saturated: Optional[Any] = None,
    min_completion_tokens: int = DEFAULT_MIN_COMPLETION_TOKENS,
) -> dict[str, Any]:
    """Summarize whether a batch of rollout groups carries a learning signal.

    Every input is ``[num_groups, group_size]``, or flat together with
    ``group_size``: the shaped rewards, per-completion correctness and format
    validity, generated token counts, and whether the completion ended by
    exhausting the generation budget.

    Group fractions (they partition the groups by correctness):
    ``all_wrong_group_frac``, ``mixed_correctness_group_frac``,
    ``all_correct_group_frac``. An all-wrong group has identical rewards and
    contributes no gradient under either reward.

    ``nonzero_shaped_advantage_group_frac``
        Groups whose shaped rewards span more than ``1e-6``, that is, groups
        with at least one non-zero advantage. It exceeds the mixed fraction
        only through all-correct groups separated by the length term.

    Completion rates: ``valid_format_rate``, ``truncation_rate``,
    ``accuracy``, and

    ``premature_eos_rate``
        Completions that stopped on a stop token (not truncated) yet either
        lack a valid final answer or are shorter than
        ``min_completion_tokens``.
    ``max_penalty_saturation_rate``
        Among correct, valid completions, the share at the maximum length
        penalty; ``nan`` when there are none or the flags are not supplied.
    """
    reward_groups = _as_groups(rewards, group_size, torch.float64)
    shape = reward_groups.shape

    def like(values: Any, dtype: torch.dtype) -> Tensor:
        groups = _as_groups(values, group_size, dtype)
        if groups.shape != shape:
            raise ValueError(f"all inputs must share the shape {tuple(shape)}, got {tuple(groups.shape)}")
        return groups

    correct = like(is_correct, torch.bool)
    valid = like(valid_format, torch.bool)
    lengths = like(token_lengths, torch.float64)
    cut = like(truncated, torch.bool)
    if not bool(torch.isfinite(reward_groups).all()):
        raise ValueError("rewards must be finite")

    all_wrong = ~correct.any(dim=1)
    all_correct = correct.all(dim=1)
    mixed = ~all_wrong & ~all_correct
    spread = reward_groups.max(dim=1).values - reward_groups.min(dim=1).values
    premature = ~cut & (~valid | (lengths < min_completion_tokens))

    rewarded = correct & valid
    saturation_rate = math.nan
    if max_penalty_saturated is not None and bool(rewarded.any()):
        saturated = like(max_penalty_saturated, torch.bool)
        saturation_rate = saturated[rewarded].double().mean().item()

    def frac(mask: Tensor) -> float:
        return mask.double().mean().item()

    return {
        "num_groups": shape[0],
        "group_size": shape[1],
        "num_completions": shape[0] * shape[1],
        "all_wrong_group_frac": frac(all_wrong),
        "mixed_correctness_group_frac": frac(mixed),
        "all_correct_group_frac": frac(all_correct),
        "nonzero_shaped_advantage_group_frac": frac(spread > GRPO_DEGENERATE_SPREAD),
        "accuracy": frac(correct),
        "valid_format_rate": frac(valid),
        "premature_eos_rate": frac(premature),
        "truncation_rate": frac(cut),
        "max_penalty_saturation_rate": saturation_rate,
        "mean_reward": reward_groups.mean().item(),
        "mean_token_length": lengths.mean().item(),
        "min_completion_tokens": min_completion_tokens,
    }


def evaluate_day5_grpo_readiness_gate(
    diagnostics: dict[str, Any],
    *,
    max_all_wrong_group_frac: float = DAY5_MAX_ALL_WRONG_GROUP_FRAC,
    min_nonzero_shaped_frac: float = DAY5_MIN_NONZERO_SHAPED_FRAC,
    min_valid_format_rate: float = DAY5_MIN_VALID_FORMAT_RATE,
) -> dict[str, Any]:
    """Decide whether GRPO may start from the recovered distillation checkpoint.

    ``diagnostics`` comes from :func:`compute_grpo_group_diagnostics` on a
    prompt slice sampled from that checkpoint. All three checks must hold:

    1. ``all_wrong_group_frac <= max_all_wrong_group_frac``: enough groups
       contain a correct answer to learn from.
    2. ``nonzero_shaped_advantage_group_frac >= min_nonzero_shaped_frac``:
       enough groups have a non-zero advantage.
    3. ``valid_format_rate >= min_valid_format_rate``: the format is stable
       enough that reward differences reflect answers, not parsing.

    A non-finite diagnostic fails its check. When the gate fails, the sprint
    stays with distillation (or adjusts the prompt slice) instead of starting
    an RL stage with sparse or dead gradients.
    """
    observed = {
        "all_wrong_group_frac": float(diagnostics["all_wrong_group_frac"]),
        "nonzero_shaped_advantage_group_frac": float(diagnostics["nonzero_shaped_advantage_group_frac"]),
        "valid_format_rate": float(diagnostics["valid_format_rate"]),
    }
    checks = {
        "all_wrong_group_frac": observed["all_wrong_group_frac"] <= max_all_wrong_group_frac,
        "nonzero_shaped_advantage_group_frac": observed["nonzero_shaped_advantage_group_frac"] >= min_nonzero_shaped_frac,
        "valid_format_rate": observed["valid_format_rate"] >= min_valid_format_rate,
    }
    ready = all(checks.values())
    return {
        "ready": ready,
        "decision": "launch_grpo" if ready else "continue_distillation_or_adjust_prompts",
        "checks": checks,
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "observed": observed,
        "thresholds": {
            "max_all_wrong_group_frac": max_all_wrong_group_frac,
            "min_nonzero_shaped_frac": min_nonzero_shaped_frac,
            "min_valid_format_rate": min_valid_format_rate,
        },
    }


# ---------------------------------------------------------------------------
# Distortion-proxy prompt sampling
# ---------------------------------------------------------------------------


def compute_distortion_sampling_weights(
    trace_mean_distortions: Any,
    *,
    high_fraction: float = DEFAULT_HIGH_DISTORTION_FRACTION,
    high_quantile: float = DEFAULT_HIGH_DISTORTION_QUANTILE,
) -> dict[str, Any]:
    """Sampling probabilities over traces: part high-distortion, part uniform.

    ``trace_mean_distortions`` holds one score per cached trace,
    ``S_i = mean_t D_t``: the per-token divergence between the BF16 teacher
    and the W3 model on the teacher's own prefix, averaged over the trace's
    active tokens. It is a **quantization-distortion proxy** from one
    teacher-forced forward pass. It measures how far the quantized model's
    next-token distributions have moved, not whether its own rollouts fail.

    The result is a mixture: with probability ``high_fraction`` a trace is
    drawn uniformly from the high-distortion stratum (``S_i >= threshold``,
    the ``high_quantile`` quantile of the scores), otherwise uniformly from
    all traces. Every trace keeps a non-zero probability. Because the uniform
    component also lands in the stratum, the stratum's total mass is
    ``high_fraction + (1 - high_fraction) * num_high / num_traces``.
    """
    if not 0.0 <= high_fraction <= 1.0:
        raise ValueError("high_fraction must lie in [0, 1]")
    if not 0.0 <= high_quantile <= 1.0:
        raise ValueError("high_quantile must lie in [0, 1]")
    scores = torch.as_tensor(trace_mean_distortions, dtype=torch.float64).reshape(-1)
    if scores.numel() == 0:
        raise ValueError("at least one trace is required")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("distortion scores must be finite")

    threshold = torch.quantile(scores, high_quantile).item()
    high = scores >= threshold
    num_traces, num_high = scores.numel(), int(high.sum())
    probabilities = torch.full_like(scores, (1.0 - high_fraction) / num_traces)
    probabilities[high] += high_fraction / num_high
    probabilities = probabilities / probabilities.sum()
    return {
        "probabilities": probabilities,
        "label": DISTORTION_PROXY_LABEL,
        "threshold": threshold,
        "high_quantile": high_quantile,
        "num_traces": num_traces,
        "num_high_distortion": num_high,
        "high_distortion_mask": high,
        "mixture": {"high_distortion": high_fraction, "uniform": 1.0 - high_fraction},
        "high_stratum_total_mass": probabilities[high].sum().item(),
    }
