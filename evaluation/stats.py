"""Endpoints, paired bootstrap, the joint decision rule and H1b windowing.

Implements ``docs/preregistration.md`` sections 6.1 and 6.2.

Primary scientific endpoint: ``Delta = Pass@8(EOPD) - Pass@8(OPD)`` on the
sealed benchmark. Primary practical endpoint: the cost ratio
``R = tokens-per-correct(EOPD) / tokens-per-correct(OPD)``. Both get paired
per-problem bootstrap confidence intervals, and the pair of intervals is
mapped to one of six pre-registered outcomes.

Probabilities are fractions in ``[0, 1]`` throughout; fields ending in
``_pp`` are the same quantities in percentage points.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional, Sequence

import torch
from torch import Tensor

DEFAULT_PASS_K = 8
BOOTSTRAP_RESAMPLES = 10_000
CI_LEVEL = 0.95
EFFICIENCY_NON_INFERIORITY_UB = 1.10
EFFICIENCY_EQUIVALENCE_LB = 0.90
PRACTICAL_EQUIVALENCE_DELTA_PP = 2.0
H1A_CONCENTRATION_TOP_PCT = 15.0
H1A_NUM_BINS = 10
BUDGET_FRONTIER_TOKENS = (512, 1024, 2048, 4096, 8192)
BUDGET_FRONTIER_METRIC_LABEL = "correct_completion_within_token_budget"
BUDGET_FRONTIER_DISCLOSURE = "derived from archived natural completions; not budget-prompted generation"
PRE_ONSET_LOOKAHEAD_TOKENS = 64
ANNOTATOR_CONFIDENCE_LEVELS = ("high", "medium", "low")

JOINT_OUTCOMES = (
    "positive_joint_effect",
    "negative_accuracy_effect",
    "mixed_trade_off",
    "practical_equivalence",
    "inconclusive",
    "training_engineering_failure",
)
POSITIVE_SUBTYPES = ("accuracy_gain_non_inferior_cost", "equivalent_accuracy_efficiency_gain")


# ---------------------------------------------------------------------------
# Pass@k and cost per correct
# ---------------------------------------------------------------------------


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Pass@k from ``c`` correct among ``n`` samples of one problem.

    ``1 - C(n - c, k) / C(n, k)``: the probability that a random size-``k``
    subset of the ``n`` samples contains a correct one. For ``n == k`` it is
    the indicator of at least one correct sample. Raises ``ValueError`` when
    ``n < k``; Pass@k is never estimated from fewer than ``k`` samples.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if n < k:
        raise ValueError(f"Pass@{k} needs at least {k} samples per problem, got n={n}")
    if not 0 <= c <= n:
        raise ValueError(f"number correct must lie in [0, {n}], got {c}")
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _per_problem_pass_at_k(correct: Tensor, k: int) -> Tensor:
    """Unbiased Pass@k for each row of a ``[problems, samples]`` 0/1 matrix."""
    n = correct.shape[1]
    table = torch.tensor([unbiased_pass_at_k(n, c, k) for c in range(n + 1)], dtype=torch.float64)
    return table[correct.sum(dim=1).long()]


def compute_cost_per_correct(costs: Any, corrects: Any) -> float:
    """Aggregate cost per correct answer: ``sum(costs) / number correct``.

    This is the ratio of totals over all completions, not a mean of
    per-problem ratios. Returns ``inf`` when nothing is correct.
    """
    cost_values = torch.as_tensor(costs, dtype=torch.float64).reshape(-1)
    correct_values = torch.as_tensor(corrects).reshape(-1)
    if cost_values.shape != correct_values.shape:
        raise ValueError("costs and corrects must have the same number of entries")
    num_correct = int(correct_values.bool().sum())
    if num_correct == 0:
        return math.inf
    return cost_values.sum().item() / num_correct


def summarize_arm_costs(
    tokens: Any,
    corrects: Any,
    snapped_bf16_gpu_sec: Optional[Any] = None,
    packed_weight_gpu_sec: Optional[Any] = None,
) -> dict[str, Any]:
    """Cost per correct for one arm at the three scopes the protocol separates.

    ``tokens_per_correct`` is behavioral. ``snapped_bf16_gpu_sec_per_correct``
    is wall-clock cost of the BF16 emulation, and
    ``packed_weight_gpu_sec_per_correct`` is the physical packed-weight cost
    measured in Stage 2B; each is ``None`` unless its measurements are given.
    """
    correct_values = torch.as_tensor(corrects).reshape(-1)
    num_completions = correct_values.numel()
    num_correct = int(correct_values.bool().sum())

    def scope(costs: Optional[Any]) -> Optional[float]:
        return None if costs is None else compute_cost_per_correct(costs, corrects)

    return {
        "num_completions": num_completions,
        "num_correct": num_correct,
        "accuracy": num_correct / num_completions if num_completions else math.nan,
        "tokens_per_correct": compute_cost_per_correct(tokens, corrects),
        "snapped_bf16_gpu_sec_per_correct": scope(snapped_bf16_gpu_sec),
        "packed_weight_gpu_sec_per_correct": scope(packed_weight_gpu_sec),
    }


# ---------------------------------------------------------------------------
# Paired bootstrap
# ---------------------------------------------------------------------------


def _percentile(sorted_values: Tensor, fraction: float) -> float:
    """Percentile of an ascending tensor with linear interpolation.

    Falls back to the upper order statistic where interpolation would involve
    an infinite value.
    """
    position = fraction * (sorted_values.numel() - 1)
    lower = math.floor(position)
    upper = min(lower + 1, sorted_values.numel() - 1)
    low, high = sorted_values[lower].item(), sorted_values[upper].item()
    weight = position - lower
    if weight == 0.0 or low == high:
        return low
    if math.isinf(low) or math.isinf(high):
        return high
    return low + weight * (high - low)


def _cost_ratio(tokens_a: Tensor, correct_a: Tensor, tokens_b: Tensor, correct_b: Tensor) -> Tensor:
    """``(tokens_a / correct_a) / (tokens_b / correct_b)`` with explicit edge cases.

    ``inf`` when only arm A has no correct answer (its cost is infinite),
    ``0`` when only arm B has none, ``nan`` when neither has any.
    """
    cost_a = torch.where(correct_a > 0, tokens_a / correct_a, torch.full_like(tokens_a, math.inf))
    cost_b = torch.where(correct_b > 0, tokens_b / correct_b, torch.full_like(tokens_b, math.inf))
    return cost_a / cost_b


def paired_bootstrap_eopd_vs_opd(
    eopd_correct: Any,
    eopd_tokens: Any,
    opd_correct: Any,
    opd_tokens: Any,
    *,
    k: int = DEFAULT_PASS_K,
    num_resamples: int = BOOTSTRAP_RESAMPLES,
    ci_level: float = CI_LEVEL,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired per-problem bootstrap CIs for the two primary endpoints.

    All four inputs are ``[problems, samples]``: 0/1 correctness and token
    counts per completion, with row ``i`` referring to the same problem in
    both arms. Each resample draws ``problems`` row indices with replacement
    and applies them to both arms, keeping every completion of a drawn
    problem. Intervals are percentile intervals.

    Returns point estimates and intervals for ``Delta`` (``delta*`` in
    probability units, ``delta_pp*`` in percentage points) and for the cost
    ratio ``R`` (``ratio*``). A resample in which only EOPD has no correct
    answer gives ``R = inf``; only OPD, ``R = 0``; both, ``R`` is undefined.
    Undefined draws are counted in ``num_undefined_ratio_draws`` and treated
    as ``+inf`` when taking percentiles, so they can only widen the upper
    bound.
    """
    arrays = [torch.as_tensor(x) for x in (eopd_correct, eopd_tokens, opd_correct, opd_tokens)]
    shape = arrays[0].shape
    if len(shape) != 2 or any(a.shape != shape for a in arrays):
        raise ValueError("all inputs must share one [problems, samples] shape")
    num_problems, n = shape
    if num_problems < 1:
        raise ValueError("at least one problem is required")
    if n < k:
        raise ValueError(f"Pass@{k} needs at least {k} samples per problem, got n={n}")
    if num_resamples < 1 or not 0.0 < ci_level < 1.0:
        raise ValueError("num_resamples must be positive and ci_level must lie in (0, 1)")

    e_correct, o_correct = arrays[0].bool(), arrays[2].bool()
    e_tokens, o_tokens = arrays[1].double(), arrays[3].double()

    e_pass = _per_problem_pass_at_k(e_correct, k)
    o_pass = _per_problem_pass_at_k(o_correct, k)
    e_tok, o_tok = e_tokens.sum(dim=1), o_tokens.sum(dim=1)
    e_cor, o_cor = e_correct.double().sum(dim=1), o_correct.double().sum(dim=1)

    generator = torch.Generator().manual_seed(seed)
    deltas, ratios = [], []
    for start in range(0, num_resamples, 1000):
        rows = min(1000, num_resamples - start)
        idx = torch.randint(0, num_problems, (rows, num_problems), generator=generator)
        deltas.append(e_pass[idx].mean(dim=1) - o_pass[idx].mean(dim=1))
        ratios.append(
            _cost_ratio(e_tok[idx].sum(dim=1), e_cor[idx].sum(dim=1), o_tok[idx].sum(dim=1), o_cor[idx].sum(dim=1))
        )
    delta_draws = torch.cat(deltas).sort().values
    ratio_draws = torch.cat(ratios)
    undefined = torch.isnan(ratio_draws)
    num_undefined = int(undefined.sum())
    num_infinite = int(torch.isinf(ratio_draws).sum())
    ratio_draws = torch.where(undefined, torch.full_like(ratio_draws, math.inf), ratio_draws).sort().values

    tail = (1.0 - ci_level) / 2.0
    delta = (e_pass.mean() - o_pass.mean()).item()
    delta_low, delta_high = _percentile(delta_draws, tail), _percentile(delta_draws, 1.0 - tail)
    ratio = _cost_ratio(e_tok.sum(), e_cor.sum(), o_tok.sum(), o_cor.sum()).item()
    return {
        "k": k,
        "num_problems": num_problems,
        "samples_per_problem": n,
        "num_resamples": num_resamples,
        "ci_level": ci_level,
        "seed": seed,
        "pass_at_k_eopd": e_pass.mean().item(),
        "pass_at_k_opd": o_pass.mean().item(),
        "delta": delta,
        "delta_ci_low": delta_low,
        "delta_ci_high": delta_high,
        "delta_pp": 100.0 * delta,
        "delta_pp_ci_low": 100.0 * delta_low,
        "delta_pp_ci_high": 100.0 * delta_high,
        "tokens_per_correct_eopd": compute_cost_per_correct(e_tokens, e_correct),
        "tokens_per_correct_opd": compute_cost_per_correct(o_tokens, o_correct),
        "ratio": ratio,
        "ratio_ci_low": _percentile(ratio_draws, tail),
        "ratio_ci_high": _percentile(ratio_draws, 1.0 - tail),
        "num_infinite_ratio_draws": num_infinite,
        "num_undefined_ratio_draws": num_undefined,
    }


# ---------------------------------------------------------------------------
# Joint decision rule
# ---------------------------------------------------------------------------


def classify_joint_ci_outcome_detailed(
    delta_ci_low: float,
    delta_ci_high: float,
    ratio_ci_high: float,
    *,
    ratio_ci_low: Optional[float] = None,
    engineering_failure: bool = False,
) -> dict[str, Any]:
    """Map the two confidence intervals to one registered outcome and subtype.

    ``delta_ci_low`` / ``delta_ci_high`` bound ``Delta`` in probability units;
    ``ratio_ci_low`` / ``ratio_ci_high`` bound the cost ratio ``R``. The
    accuracy equivalence band is ``[-2, +2]`` pp, the efficiency equivalence
    band ``[0.90, 1.10]``. Rules are applied in this order and the first match
    wins, so the six outcomes are mutually exclusive and exhaustive:

    1. ``training_engineering_failure`` if ``engineering_failure``.
    2. ``positive_joint_effect`` / ``accuracy_gain_non_inferior_cost`` if
       ``delta_ci_low > 0`` and ``ratio_ci_high <= 1.10``.
    3. ``negative_accuracy_effect`` if ``delta_ci_high < 0``.
    4. ``mixed_trade_off`` if ``delta_ci_low > 0`` and ``ratio_ci_high > 1.10``.
    5. ``positive_joint_effect`` / ``equivalent_accuracy_efficiency_gain`` if
       the ``Delta`` interval lies inside the accuracy band and
       ``ratio_ci_high < 0.90``. This is an efficiency gain at equivalent
       accuracy and is not a Pass@8 gain.
    6. ``practical_equivalence`` if the ``Delta`` interval lies inside the
       accuracy band and the ``R`` interval inside ``[0.90, 1.10]``.
    7. ``inconclusive`` otherwise.

    Rules 2 to 4 remove every ``Delta`` interval that excludes zero before the
    equivalence rules are reached, so rules 5 and 6 only ever apply to an
    interval that contains zero. A significant Pass@8 loss is always
    ``negative_accuracy_effect``, whatever the efficiency.

    Band edges are inclusive; ``ratio_ci_high < 0.90`` is strict. A ``nan``
    bound satisfies no condition, so it yields ``inconclusive`` unless the
    accuracy effect is negative. When ``ratio_ci_low`` is omitted it is taken
    as 1.0, which reduces rule 6 to the upper bound alone; pass the real
    bound wherever the result is reported.

    Returns ``{"outcome", "subtype", ...}`` with the inputs and thresholds;
    ``subtype`` is ``None`` except for ``positive_joint_effect``.
    """
    if delta_ci_low > delta_ci_high:
        raise ValueError("delta_ci_low must not exceed delta_ci_high")
    ratio_low = 1.0 if ratio_ci_low is None else ratio_ci_low
    if ratio_ci_low is not None and ratio_ci_low > ratio_ci_high:
        raise ValueError("ratio_ci_low must not exceed ratio_ci_high")
    band = PRACTICAL_EQUIVALENCE_DELTA_PP / 100.0
    accuracy_equivalent = delta_ci_low >= -band and delta_ci_high <= band
    accuracy_gain = delta_ci_low > 0.0

    subtype: Optional[str] = None
    if engineering_failure:
        outcome = "training_engineering_failure"
    elif accuracy_gain and ratio_ci_high <= EFFICIENCY_NON_INFERIORITY_UB:
        outcome, subtype = "positive_joint_effect", "accuracy_gain_non_inferior_cost"
    elif delta_ci_high < 0.0:
        outcome = "negative_accuracy_effect"
    elif accuracy_gain and ratio_ci_high > EFFICIENCY_NON_INFERIORITY_UB:
        outcome = "mixed_trade_off"
    elif accuracy_equivalent and ratio_ci_high < EFFICIENCY_EQUIVALENCE_LB:
        outcome, subtype = "positive_joint_effect", "equivalent_accuracy_efficiency_gain"
    elif (
        accuracy_equivalent
        and ratio_low >= EFFICIENCY_EQUIVALENCE_LB
        and ratio_ci_high <= EFFICIENCY_NON_INFERIORITY_UB
    ):
        outcome = "practical_equivalence"
    else:
        outcome = "inconclusive"
    return {
        "outcome": outcome,
        "subtype": subtype,
        "delta_ci_low": delta_ci_low,
        "delta_ci_high": delta_ci_high,
        "ratio_ci_low": ratio_ci_low,
        "ratio_ci_high": ratio_ci_high,
        "engineering_failure": engineering_failure,
        "thresholds": {
            "practical_equivalence_delta_pp": PRACTICAL_EQUIVALENCE_DELTA_PP,
            "efficiency_equivalence_lb": EFFICIENCY_EQUIVALENCE_LB,
            "efficiency_non_inferiority_ub": EFFICIENCY_NON_INFERIORITY_UB,
        },
    }


def classify_joint_ci_outcome(
    delta_ci_low: float,
    delta_ci_high: float,
    ratio_ci_high: float,
    *,
    ratio_ci_low: Optional[float] = None,
    engineering_failure: bool = False,
) -> str:
    """Outcome name from :func:`classify_joint_ci_outcome_detailed`."""
    return classify_joint_ci_outcome_detailed(
        delta_ci_low,
        delta_ci_high,
        ratio_ci_high,
        ratio_ci_low=ratio_ci_low,
        engineering_failure=engineering_failure,
    )["outcome"]


# ---------------------------------------------------------------------------
# H1a: localization of distortion at high-entropy positions
# ---------------------------------------------------------------------------


def _average_ranks(values: Tensor) -> Tensor:
    """Ranks starting at 1, with tied values sharing the mean of their ranks."""
    order = torch.argsort(values, stable=True)
    ordered = values[order]
    _, counts = torch.unique_consecutive(ordered, return_counts=True)
    ends = counts.cumsum(0).double()
    starts = ends - counts.double() + 1.0
    ranks = torch.empty(values.numel(), dtype=torch.float64)
    ranks[order] = torch.repeat_interleave((starts + ends) / 2.0, counts)
    return ranks


def spearman_rank_correlation(x: Any, y: Any) -> float:
    """Spearman rank correlation with average ranks for ties.

    The Pearson correlation of the two rank vectors. ``nan`` when either
    input is constant or fewer than two values are given.
    """
    a = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
    b = torch.as_tensor(y, dtype=torch.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("inputs must have the same number of entries")
    if a.numel() < 2:
        return math.nan
    ranks_a = _average_ranks(a)
    ranks_b = _average_ranks(b)
    centered_a = ranks_a - ranks_a.mean()
    centered_b = ranks_b - ranks_b.mean()
    denom = math.sqrt((centered_a**2).sum().item() * (centered_b**2).sum().item())
    if denom == 0.0:
        return math.nan
    return (centered_a * centered_b).sum().item() / denom


def compute_h1a_localization(
    teacher_entropies: Any,
    token_kls: Any,
    mask: Optional[Any] = None,
    top_pct: float = H1A_CONCENTRATION_TOP_PCT,
    num_bins: int = H1A_NUM_BINS,
) -> dict[str, Any]:
    """H1a statistics: does per-token KL concentrate at high-entropy positions?

    ``teacher_entropies`` are full-vocabulary teacher entropies ``H_t`` and
    ``token_kls`` the per-token divergences ``D_t`` between the BF16 teacher
    and the quantized student on the same prefixes, both in nats and of the
    same shape; ``mask`` selects the active completion tokens.

    ``concentration``
        ``C = sum(D_t for t in S) / sum(D_t)`` with ``S`` the ``top_pct``
        percent highest-entropy tokens (``ceil`` of the count, ties resolved
        by position). ``nan`` when the total divergence is zero.
    ``top_fraction`` / ``concentration_ratio``
        ``|S| / N``, the value ``C`` takes when divergence is spread evenly,
        and ``C`` divided by it.
    ``spearman_rho``
        Rank correlation between ``H_t`` and ``D_t``, average ranks for ties.
    ``bins``
        ``num_bins`` equal-count bins of tokens ordered by entropy, each with
        its token count, entropy range, mean entropy and mean divergence.
        Fewer bins are returned when there are fewer tokens than bins.

    Compute it separately for teacher-generated and student-generated
    prefixes; the two are different populations.
    """
    if not 0.0 < top_pct <= 100.0:
        raise ValueError("top_pct must lie in (0, 100]")
    if num_bins < 1:
        raise ValueError("num_bins must be at least 1")
    entropy = torch.as_tensor(teacher_entropies, dtype=torch.float64).reshape(-1)
    divergence = torch.as_tensor(token_kls, dtype=torch.float64).reshape(-1)
    if entropy.shape != divergence.shape:
        raise ValueError("teacher_entropies and token_kls must have the same shape")
    if mask is not None:
        active = torch.as_tensor(mask).reshape(-1).bool()
        if active.shape != entropy.shape:
            raise ValueError("mask must have the same shape as teacher_entropies")
        entropy, divergence = entropy[active], divergence[active]
    num_tokens = entropy.numel()
    if num_tokens == 0:
        raise ValueError("H1a localization needs at least one active token")
    if not bool(torch.isfinite(entropy).all()) or not bool(torch.isfinite(divergence).all()):
        raise ValueError("entropies and divergences must be finite on active tokens")

    num_top = max(1, math.ceil(num_tokens * top_pct / 100.0))
    descending = torch.argsort(entropy, descending=True, stable=True)
    top = descending[:num_top]
    total = divergence.sum().item()
    top_sum = divergence[top].sum().item()
    top_fraction = num_top / num_tokens
    concentration = top_sum / total if total != 0.0 else math.nan

    ascending = torch.argsort(entropy, stable=True)
    bins = []
    for index, members in enumerate(torch.tensor_split(ascending, min(num_bins, num_tokens))):
        bins.append(
            {
                "bin": index,
                "num_tokens": int(members.numel()),
                "entropy_low": entropy[members].min().item(),
                "entropy_high": entropy[members].max().item(),
                "mean_entropy": entropy[members].mean().item(),
                "mean_kl": divergence[members].mean().item(),
            }
        )
    return {
        "num_tokens": num_tokens,
        "top_pct": top_pct,
        "num_top_tokens": num_top,
        "top_fraction": top_fraction,
        "entropy_threshold_nats": entropy[top[-1]].item(),
        "total_kl": total,
        "top_kl": top_sum,
        "concentration": concentration,
        "concentration_ratio": concentration / top_fraction,
        "spearman_rho": spearman_rank_correlation(entropy, divergence),
        "mean_entropy": entropy.mean().item(),
        "mean_kl": divergence.mean().item(),
        "num_bins": len(bins),
        "bins": bins,
    }


# ---------------------------------------------------------------------------
# Tokens to first success
# ---------------------------------------------------------------------------


def compute_tokens_to_first_success(tokens: Any, corrects: Any) -> dict[str, Any]:
    """Sequential cost of reaching a first correct answer, per solved problem.

    ``tokens`` and ``corrects`` are ``[problems, samples]``, with the samples
    of a problem in the order they were drawn. For a solved problem the cost
    is the total length of its attempts up to and including the first correct
    one. This is an oracle quantity: stopping there requires knowing which
    attempt is correct. Unsolved problems have no first success; their full
    token count is reported separately as ``unsolved_token_overhead`` and is
    not mixed into the per-solved-problem mean.

    ``tokens_per_correct`` is the aggregate ``T_C`` over every attempt of
    every problem, the cost without an oracle, returned alongside for
    contrast.
    """
    token_values = torch.as_tensor(tokens, dtype=torch.float64)
    correct_values = torch.as_tensor(corrects).bool()
    if token_values.ndim != 2 or token_values.shape != correct_values.shape:
        raise ValueError("tokens and corrects must share one [problems, samples] shape")
    num_problems, num_samples = token_values.shape
    if num_problems < 1 or num_samples < 1:
        raise ValueError("at least one problem and one sample are required")

    solved = correct_values.any(dim=1)
    first = correct_values.int().argmax(dim=1)
    positions = torch.arange(num_samples).unsqueeze(0)
    counted = positions <= first.unsqueeze(1)
    to_first = (token_values * counted).sum(dim=1)

    num_solved = int(solved.sum())
    first_success_total = to_first[solved].sum().item()
    overhead = token_values[~solved].sum().item()
    return {
        "num_problems": num_problems,
        "samples_per_problem": num_samples,
        "num_solved_problems": num_solved,
        "num_unsolved_problems": num_problems - num_solved,
        "total_tokens_to_first_success": first_success_total,
        "mean_tokens_to_first_success": first_success_total / num_solved if num_solved else math.nan,
        "mean_attempts_to_first_success": (first[solved].double() + 1.0).mean().item() if num_solved else math.nan,
        "unsolved_token_overhead": overhead,
        "tokens_per_solved_problem_with_overhead": (
            (first_success_total + overhead) / num_solved if num_solved else math.inf
        ),
        "tokens_per_correct": compute_cost_per_correct(token_values, correct_values),
    }


# ---------------------------------------------------------------------------
# Fixed-budget frontier
# ---------------------------------------------------------------------------


def compute_budget_frontier(
    correct: Any,
    tokens: Any,
    *,
    budgets: Sequence[int] = BUDGET_FRONTIER_TOKENS,
    k: int = 1,
    baseline_correct: Optional[Any] = None,
    baseline_tokens: Optional[Any] = None,
    num_resamples: int = BOOTSTRAP_RESAMPLES,
    ci_level: float = CI_LEVEL,
    seed: int = 0,
) -> dict[str, Any]:
    """Accuracy as a function of a per-completion token budget.

    ``correct`` and ``tokens`` are ``[problems, samples]``: 0/1 correctness
    and generated token counts of archived completions. At budget ``B`` a
    completion counts as solved when it is correct **and** used at most ``B``
    tokens. Per budget the result holds

    ``within_budget_correct_rate`` / ``pass_at_1``
        The share of completions solved within the budget. For equal sample
        counts per problem this is the unbiased Pass@1, so the two fields
        carry the same number under both names.
    ``pass_at_k``
        Unbiased Pass@k of the within-budget indicator, when ``k > 1``.
        Requires at least ``k`` samples per problem.

    With a paired baseline arm (same problems in the same row order; its
    sample count may differ), each budget also gets ``delta_within_budget``
    = this arm minus the baseline, with a paired per-problem percentile
    bootstrap interval, in probability units and in percentage points (and
    ``delta_pass_at_k`` likewise when ``k > 1``). One set of resampled
    problem indices is used for both arms and for every budget.

    The metric is **"correct completion within token budget"**. It is derived
    from completions generated without a length limit of ``B`` and then
    thresholded; it is not the accuracy of a model prompted or truncated to
    ``B`` tokens, which could differ. Both statements are stamped on the
    result. The curve is non-decreasing in ``B`` by construction.
    """
    correct_values = torch.as_tensor(correct).bool()
    token_values = torch.as_tensor(tokens, dtype=torch.float64)
    if correct_values.ndim != 2 or correct_values.shape != token_values.shape:
        raise ValueError("correct and tokens must share one [problems, samples] shape")
    num_problems, n = correct_values.shape
    if num_problems < 1 or n < 1:
        raise ValueError("at least one problem and one sample are required")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if n < k:
        raise ValueError(f"Pass@{k} needs at least {k} samples per problem, got n={n}")
    budget_list = [int(b) for b in budgets]
    if not budget_list or any(b < 1 for b in budget_list) or sorted(set(budget_list)) != budget_list:
        raise ValueError("budgets must be a strictly increasing sequence of positive integers")
    if num_resamples < 1 or not 0.0 < ci_level < 1.0:
        raise ValueError("num_resamples must be positive and ci_level must lie in (0, 1)")
    if (baseline_correct is None) != (baseline_tokens is None):
        raise ValueError("baseline_correct and baseline_tokens must be given together")

    has_baseline = baseline_correct is not None
    if has_baseline:
        base_correct = torch.as_tensor(baseline_correct).bool()
        base_tokens = torch.as_tensor(baseline_tokens, dtype=torch.float64)
        if base_correct.ndim != 2 or base_correct.shape != base_tokens.shape:
            raise ValueError("baseline_correct and baseline_tokens must share one [problems, samples] shape")
        if base_correct.shape[0] != num_problems:
            raise ValueError("the baseline must cover the same problems, in the same order")
        if base_correct.shape[1] < k:
            raise ValueError(f"Pass@{k} needs at least {k} baseline samples per problem, got n={base_correct.shape[1]}")

    def per_problem(arm_correct: Tensor, arm_tokens: Tensor, budget: int) -> tuple[Tensor, Tensor]:
        solved = arm_correct & (arm_tokens <= budget)
        return solved.double().mean(dim=1), _per_problem_pass_at_k(solved, k)

    arm = [per_problem(correct_values, token_values, b) for b in budget_list]
    base = [per_problem(base_correct, base_tokens, b) for b in budget_list] if has_baseline else None

    draws_rate = [[] for _ in budget_list]
    draws_pass = [[] for _ in budget_list]
    if has_baseline:
        generator = torch.Generator().manual_seed(seed)
        for start in range(0, num_resamples, 1000):
            rows = min(1000, num_resamples - start)
            idx = torch.randint(0, num_problems, (rows, num_problems), generator=generator)
            for position in range(len(budget_list)):
                draws_rate[position].append((arm[position][0] - base[position][0])[idx].mean(dim=1))
                draws_pass[position].append((arm[position][1] - base[position][1])[idx].mean(dim=1))

    tail = (1.0 - ci_level) / 2.0

    def interval(chunks: list[Tensor]) -> tuple[float, float]:
        ordered = torch.cat(chunks).sort().values
        return _percentile(ordered, tail), _percentile(ordered, 1.0 - tail)

    entries = []
    for position, budget in enumerate(budget_list):
        rate, passed = arm[position][0].mean().item(), arm[position][1].mean().item()
        entry: dict[str, Any] = {
            "budget_tokens": budget,
            "within_budget_correct_rate": rate,
            "pass_at_1": rate,
        }
        if k > 1:
            entry["pass_at_k"] = passed
        if has_baseline:
            base_rate, base_passed = base[position][0].mean().item(), base[position][1].mean().item()
            low, high = interval(draws_rate[position])
            entry.update(
                baseline_within_budget_correct_rate=base_rate,
                delta_within_budget=rate - base_rate,
                delta_within_budget_ci_low=low,
                delta_within_budget_ci_high=high,
                delta_within_budget_pp=100.0 * (rate - base_rate),
                delta_within_budget_pp_ci_low=100.0 * low,
                delta_within_budget_pp_ci_high=100.0 * high,
            )
            if k > 1:
                low, high = interval(draws_pass[position])
                entry.update(
                    baseline_pass_at_k=base_passed,
                    delta_pass_at_k=passed - base_passed,
                    delta_pass_at_k_ci_low=low,
                    delta_pass_at_k_ci_high=high,
                )
        entries.append(entry)

    return {
        "metric_label": BUDGET_FRONTIER_METRIC_LABEL,
        "disclosure": BUDGET_FRONTIER_DISCLOSURE,
        "k": k,
        "num_problems": num_problems,
        "samples_per_problem": n,
        "baseline_samples_per_problem": int(base_correct.shape[1]) if has_baseline else None,
        "num_resamples": num_resamples if has_baseline else 0,
        "ci_level": ci_level,
        "seed": seed,
        "budgets": budget_list,
        "unbounded_correct_rate": correct_values.double().mean().item(),
        "frontier": entries,
    }


# ---------------------------------------------------------------------------
# H1b: behavioral labels and pre-onset windows
# ---------------------------------------------------------------------------


@dataclass
class BehavioralAnnotation:
    """Multi-label overthinking annotation for one trajectory.

    The five categories overlap freely. Event positions are token indices
    into the completion. ``answer_abandoned`` means a correct intermediate
    answer, reached as a genuine candidate conclusion, was later given up, so
    it requires ``correct_intermediate_found``.
    """

    repetition_loop: bool = False
    loop_start_token_idx: Optional[int] = None
    answer_abandoned: bool = False
    correct_intermediate_found: bool = False
    first_correct_token_idx: Optional[int] = None
    productive_correction: bool = False
    redundant_verification: bool = False
    truncated: bool = False
    annotator_confidence: str = "medium"

    def __post_init__(self) -> None:
        if self.annotator_confidence not in ANNOTATOR_CONFIDENCE_LEVELS:
            raise ValueError(f"annotator_confidence must be one of {ANNOTATOR_CONFIDENCE_LEVELS}")
        if self.loop_start_token_idx is not None and not self.repetition_loop:
            raise ValueError("loop_start_token_idx is set but repetition_loop is False")
        if self.first_correct_token_idx is not None and not self.correct_intermediate_found:
            raise ValueError("first_correct_token_idx is set but correct_intermediate_found is False")
        if self.answer_abandoned and not self.correct_intermediate_found:
            raise ValueError("answer_abandoned requires correct_intermediate_found")
        for name in ("loop_start_token_idx", "first_correct_token_idx"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative")

    def labels(self) -> list[str]:
        """Names of the categories that apply, in schema order."""
        names = ("repetition_loop", "answer_abandoned", "productive_correction", "redundant_verification", "truncated")
        return [name for name in names if getattr(self, name)]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_pre_onset_windows(
    trajectories: Sequence[Mapping[str, Any]],
    *,
    window: int = PRE_ONSET_LOOKAHEAD_TOKENS,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build pre-onset feature windows and matched negative windows.

    Each trajectory is a mapping with

    ``trajectory_id``
        Unique identifier.
    ``features``
        ``{name: per-token sequence}``, all of the same length.
    ``failure_onset_token_idx``
        Token index of the first failure onset, or ``None`` if the trajectory
        has no failure.
    ``truncated`` (optional, default ``False``)
        Whether the trajectory ended by exhausting the generation budget
        rather than on a stop token.

    For a failing trajectory with onset ``t`` the positive window is
    ``[max(0, t - window), t)``: only tokens strictly before the onset. Its
    negative is the same token range taken from another trajectory that
    reaches position ``t`` and has no failure onset before ``t + window``.
    A truncated trajectory is right-censored: what would have followed its
    last token is unknown. It is therefore not eligible as a negative for an
    onset ``t`` unless it has at least ``t + window`` tokens, that is, unless
    the whole ``window`` after the anchor was observed. A trajectory that
    ended on a stop token is complete and is eligible however soon after
    ``t`` it ended.

    A trajectory serves as a negative at most once; the choice among eligible
    trajectories is made with ``seed``. Positives with no eligible negative,
    or with onset 0 (no prefix), are counted in the summary and skipped.

    Records carry the window's features and prefix positions only. Sequence
    length, and anything derived from it, is deliberately absent: prediction
    must not be conditioned on how long the trajectory turned out to be.

    Returns ``(records, summary)``.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    rng = random.Random(seed)

    lengths: dict[Any, int] = {}
    by_id: dict[Any, Mapping[str, Any]] = {}
    for trajectory in trajectories:
        tid = trajectory["trajectory_id"]
        if tid in by_id:
            raise ValueError(f"duplicate trajectory_id {tid!r}")
        sizes = {len(values) for values in trajectory["features"].values()}
        if len(sizes) != 1:
            raise ValueError(f"trajectory {tid!r}: features must be non-empty and equally long")
        length = sizes.pop()
        onset = trajectory.get("failure_onset_token_idx")
        if onset is not None and not 0 <= onset < length:
            raise ValueError(f"trajectory {tid!r}: failure onset {onset} outside [0, {length})")
        by_id[tid] = trajectory
        lengths[tid] = length

    def cut(trajectory: Mapping[str, Any], start: int, end: int) -> dict[str, list]:
        return {name: list(values[start:end]) for name, values in trajectory["features"].items()}

    records: list[dict[str, Any]] = []
    used_negatives: set[Any] = set()
    skipped_no_prefix = 0
    unmatched = 0
    censored_exclusions = 0
    positives = [t for t in trajectories if t.get("failure_onset_token_idx") is not None]
    for positive in positives:
        pid = positive["trajectory_id"]
        onset = positive["failure_onset_token_idx"]
        if onset == 0:
            skipped_no_prefix += 1
            continue
        start = max(0, onset - window)
        eligible = []
        for tid, candidate in by_id.items():
            if tid == pid or tid in used_negatives or lengths[tid] < onset:
                continue
            if candidate.get("truncated", False) and lengths[tid] < onset + window:
                censored_exclusions += 1
                continue
            other_onset = candidate.get("failure_onset_token_idx")
            if other_onset is None or other_onset >= onset + window:
                eligible.append(tid)
        if not eligible:
            unmatched += 1
            continue
        negative_id = rng.choice(eligible)
        used_negatives.add(negative_id)
        common = {"pair_id": pid, "anchor_token_idx": onset, "window_start": start, "window_end": onset}
        records.append({"trajectory_id": pid, "label": 1, **common, "features": cut(positive, start, onset)})
        records.append(
            {"trajectory_id": negative_id, "label": 0, **common, "features": cut(by_id[negative_id], start, onset)}
        )

    summary = {
        "window_tokens": window,
        "negative_sampling_rule": f"matched_prefix_position_no_failure_within_{window}_tokens",
        "condition_prediction_on_final_length": False,
        "censoring_rule": f"truncated_trajectories_need_{window}_observed_tokens_after_the_anchor",
        "num_trajectories": len(by_id),
        "num_truncated_trajectories": sum(1 for t in by_id.values() if t.get("truncated", False)),
        "num_censored_negative_exclusions": censored_exclusions,
        "num_failure_trajectories": len(positives),
        "num_pairs": len(records) // 2,
        "num_positives_without_prefix": skipped_no_prefix,
        "num_positives_without_negative": unmatched,
        "seed": seed,
    }
    return records, summary
