"""Additive entropy-aware OPD, top-k forward KL, calibration and diagnostics.

Implements ``docs/preregistration.md`` sections 3.3 and 3.4 (Jin et al.,
ICML 2026, Eqs. 9-10). All entropies and KL divergences are in nats.

The EOPD loss adds a forward-KL term to the OPD surrogate at positions where
the teacher's full-vocabulary entropy exceeds ``tau``:

    L_EOPD,t = L_OPD,t + alpha * 1[H_T(c_t) > tau] * L_FKL,t

The forward KL uses the teacher's top-k tokens with the teacher renormalized
over that set. The student is never renormalized: its log-probabilities stay
normalized over the full vocabulary. The same top-k forward KL, with a larger
k, is the QAD objective on cached teacher traces.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, NamedTuple, Optional

import torch
from torch import Tensor

from objectives.opd import DEFAULT_PPO_CLIP_EPS, opd_token_loss

ENTROPY_UNITS = "nats"
LOSS_REDUCTION = "mean_over_active_completion_tokens"

DEFAULT_FKL_TOP_K = 16
DEFAULT_ALPHA = 1.0
ALPHA_SCHEDULE = (1.0, 0.5, 0.25)
TAU_PERCENTILE = 85.0
TAU_PUBLISHED_REFERENCE_NATS = 0.8

QAD_DEFAULT_TOP_K = 64
QAD_FALLBACK_TOP_K = 128
QAD_COVERAGE_HIGH_ENTROPY_TOP_PCT = 15.0
QAD_COVERAGE_PERCENTILE = 10.0
QAD_COVERAGE_MIN_P10_MASS = 0.95


# ---------------------------------------------------------------------------
# Entropy and top-k forward KL
# ---------------------------------------------------------------------------


def full_vocab_entropy(logits: Tensor) -> Tensor:
    """Shannon entropy in nats of ``softmax(logits)`` over the last dimension.

    Computed in float32 over the whole vocabulary, before any truncation.
    Tokens with zero probability (``-inf`` logits) contribute exactly zero.
    """
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    terms = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
    return -terms.sum(dim=-1)


def teacher_renormalized_topk_fkl(
    teacher_topk_logprobs: Tensor,
    student_logprobs: Tensor,
    topk_indices: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Forward KL from the top-k renormalized teacher to the full-vocab student.

    ``teacher_topk_logprobs`` holds full-vocabulary teacher log-probabilities
    of the k retained tokens, shape ``[..., k]``. ``student_logprobs`` is
    either the student's full-vocabulary log-probabilities ``[..., vocab]``
    together with ``topk_indices`` ``[..., k]``, or, when ``topk_indices`` is
    omitted, those log-probabilities already gathered at the retained tokens.
    In both cases the student values must come from a ``log_softmax`` over the
    full vocabulary; only the teacher is renormalized over the retained set.

    Returns ``(fkl, topk_mass)``: the per-position KL in nats and the teacher
    probability mass retained by the top-k set, both of shape ``[...]``.
    """
    teacher = teacher_topk_logprobs.detach().float()
    if topk_indices is not None:
        student_logprobs = student_logprobs.gather(-1, topk_indices)
    if student_logprobs.shape != teacher.shape:
        raise ValueError(
            f"student log-probs at the top-k tokens have shape {tuple(student_logprobs.shape)}, "
            f"expected {tuple(teacher.shape)}"
        )
    renorm_logprobs = torch.log_softmax(teacher, dim=-1)
    renorm_probs = renorm_logprobs.exp()
    terms = renorm_probs * (renorm_logprobs - student_logprobs.float())
    terms = torch.where(renorm_probs > 0, terms, torch.zeros_like(terms))
    return terms.sum(dim=-1), teacher.exp().sum(dim=-1)


# ---------------------------------------------------------------------------
# Additive EOPD
# ---------------------------------------------------------------------------


@dataclass
class EOPDLossOutput:
    """EOPD loss and its components.

    ``loss = opd_loss + fkl_loss``. Both components are averaged over all
    active completion tokens; ``fkl_loss`` already includes ``alpha`` and the
    entropy gate. The remaining fields are the gate diagnostics of
    :class:`EOPDGateStatistics`.
    """

    loss: Tensor
    opd_loss: Tensor
    fkl_loss: Tensor
    active_tokens: int
    eopd_active_fraction: float
    mean_topk_mass_high_entropy: float
    mean_entropy_all: float = math.nan
    mean_entropy_gated: float = math.nan
    mean_entropy_ungated: float = math.nan


class EOPDGateStatistics(NamedTuple):
    """Gate diagnostics over the active completion tokens of one batch.

    Entropies are full-vocabulary teacher entropies in nats.
    ``mean_entropy_gated`` and ``mean_topk_mass_high_entropy`` are ``nan``
    when no active token passes the gate, ``mean_entropy_ungated`` when every
    active token passes it, and ``mean_entropy_all`` when no token is active.
    """

    active_tokens: int
    eopd_active_fraction: float
    mean_topk_mass_high_entropy: float
    mean_entropy_all: float
    mean_entropy_gated: float
    mean_entropy_ungated: float


def eopd_token_loss(
    opd_token: Tensor,
    fkl_token: Tensor,
    teacher_entropy: Tensor,
    tau: float,
    alpha: float = DEFAULT_ALPHA,
) -> tuple[Tensor, Tensor]:
    """Per-token EOPD loss ``L_OPD,t + alpha * 1[H_T > tau] * L_FKL,t``.

    Returns ``(total, gated_fkl)``. The gate is strict: positions with
    ``H_T <= tau`` contribute exactly zero forward KL.
    """
    gate = teacher_entropy > tau
    gated_fkl = torch.where(gate, alpha * fkl_token, torch.zeros_like(fkl_token))
    return opd_token + gated_fkl, gated_fkl


def eopd_gate_statistics(
    teacher_entropy: Tensor,
    teacher_topk_logprobs: Tensor,
    mask: Tensor,
    tau: float,
) -> EOPDGateStatistics:
    """Realized gate fraction, retained top-k mass and entropy means.

    Everything is computed over active completion tokens only; values at
    masked positions are never read into a statistic.
    """
    active = mask.reshape(-1).bool()
    entropy = teacher_entropy.detach().reshape(-1)
    gate = active & (entropy > tau)
    ungated = active & ~gate
    active_tokens = int(active.sum())
    fraction = int(gate.sum()) / max(active_tokens, 1)

    def mean_entropy(selection: Tensor) -> float:
        return entropy[selection].double().mean().item() if selection.any() else math.nan

    if gate.any():
        topk = teacher_topk_logprobs.reshape(-1, teacher_topk_logprobs.shape[-1])[gate]
        mean_mass = topk.float().exp().sum(dim=-1).mean().item()
    else:
        mean_mass = math.nan
    return EOPDGateStatistics(
        active_tokens,
        fraction,
        mean_mass,
        mean_entropy(active),
        mean_entropy(gate),
        mean_entropy(ungated),
    )


def eopd_loss(
    student_logprobs: Tensor,
    target_ids: Tensor,
    behavior_logprobs: Tensor,
    advantage: Tensor,
    teacher_entropy: Tensor,
    teacher_topk_logprobs: Tensor,
    teacher_topk_indices: Tensor,
    mask: Tensor,
    *,
    tau: float,
    alpha: float = DEFAULT_ALPHA,
    clip_eps: float = DEFAULT_PPO_CLIP_EPS,
) -> EOPDLossOutput:
    """Published additive EOPD on full-vocabulary student log-probabilities.

    ``student_logprobs`` is ``[..., vocab]``; ``teacher_topk_*`` are
    ``[..., k]``; every other tensor is ``[...]``. The OPD term and the gated
    forward-KL term are both divided by the number of active completion
    tokens, not by the number of high-entropy tokens.
    """
    active = mask.reshape(-1).bool()
    vocab = student_logprobs.shape[-1]
    k = teacher_topk_logprobs.shape[-1]
    log_probs = student_logprobs.reshape(-1, vocab)[active]
    targets = target_ids.reshape(-1)[active]

    student_target = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    opd_token = opd_token_loss(
        student_target,
        behavior_logprobs.reshape(-1)[active],
        advantage.reshape(-1)[active],
        clip_eps,
    )
    fkl_token, _ = teacher_renormalized_topk_fkl(
        teacher_topk_logprobs.reshape(-1, k)[active],
        log_probs,
        teacher_topk_indices.reshape(-1, k)[active],
    )
    _, gated_fkl = eopd_token_loss(
        opd_token, fkl_token, teacher_entropy.reshape(-1)[active], tau, alpha
    )

    stats = eopd_gate_statistics(teacher_entropy, teacher_topk_logprobs, mask, tau)
    denom = max(stats.active_tokens, 1)
    opd = opd_token.sum() / denom
    fkl = gated_fkl.sum() / denom
    return EOPDLossOutput(opd + fkl, opd, fkl, *stats)


def qad_loss(
    student_logprobs: Tensor,
    teacher_topk_logprobs: Tensor,
    teacher_topk_indices: Tensor,
    mask: Tensor,
) -> Tensor:
    """QAD loss: top-k teacher-renormalized forward KL over active tokens.

    This is a top-k renormalized forward KL against the cached teacher, not an
    exact full-vocabulary KL.
    """
    active = mask.reshape(-1).bool()
    k = teacher_topk_logprobs.shape[-1]
    fkl, _ = teacher_renormalized_topk_fkl(
        teacher_topk_logprobs.reshape(-1, k)[active],
        student_logprobs.reshape(-1, student_logprobs.shape[-1])[active],
        teacher_topk_indices.reshape(-1, k)[active],
    )
    return fkl.sum() / max(int(active.sum()), 1)


# ---------------------------------------------------------------------------
# Calibration, coverage gate, gradient diagnostics
# ---------------------------------------------------------------------------


def _select(values: Tensor, mask: Optional[Tensor]) -> Tensor:
    flat = values.detach().reshape(-1).double()
    if mask is not None:
        flat = flat[mask.reshape(-1).bool()]
    return flat


def _percentile(values: Tensor, percentile: float) -> float:
    """Percentile with linear interpolation between order statistics."""
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"percentile must lie in [0, 100], got {percentile!r}")
    if values.numel() == 0:
        raise ValueError("cannot take a percentile of zero values")
    ordered = values.sort().values
    position = percentile / 100.0 * (ordered.numel() - 1)
    lower = math.floor(position)
    upper = min(lower + 1, ordered.numel() - 1)
    weight = position - lower
    return (ordered[lower] * (1.0 - weight) + ordered[upper] * weight).item()


def calibrate_tau(
    entropies_nats: Tensor,
    mask: Optional[Tensor] = None,
    percentile: float = TAU_PERCENTILE,
) -> float:
    """Entropy threshold ``tau``: a percentile of teacher entropies in nats.

    Intended for full-vocabulary teacher entropies on the ``dev_math`` prefix
    corpus, restricted to active tokens by ``mask``. Deterministic: sorts the
    values and interpolates linearly between order statistics.
    """
    return _percentile(_select(entropies_nats, mask), percentile)


def check_qad_cache_coverage_gate(
    teacher_entropies: Tensor,
    topk_mass: Tensor,
    mask: Optional[Tensor] = None,
    high_entropy_top_pct: float = QAD_COVERAGE_HIGH_ENTROPY_TOP_PCT,
    min_p10_mass: float = QAD_COVERAGE_MIN_P10_MASS,
    fallback_top_k: int = QAD_FALLBACK_TOP_K,
) -> dict[str, Any]:
    """Coverage gate for the top-k QAD teacher cache.

    Takes the ``high_entropy_top_pct`` percent highest-entropy active tokens
    (``ceil`` of the count, ties resolved by position) and computes the 10th
    percentile of retained top-k teacher mass on them. The gate passes when
    that value is at least ``min_p10_mass``; otherwise the cache must be
    rebuilt with ``fallback_top_k`` (or scored with a streamed full
    vocabulary) before the shared warm-start.
    """
    if not 0.0 < high_entropy_top_pct <= 100.0:
        raise ValueError("high_entropy_top_pct must lie in (0, 100]")
    entropy = _select(teacher_entropies, mask)
    mass = _select(topk_mass, mask)
    if entropy.shape != mass.shape:
        raise ValueError("teacher_entropies and topk_mass must have the same shape")
    if entropy.numel() == 0:
        raise ValueError("coverage gate needs at least one active token")

    num_high = max(1, math.ceil(entropy.numel() * high_entropy_top_pct / 100.0))
    order = torch.argsort(entropy, descending=True, stable=True)[:num_high]
    p10 = _percentile(mass[order], QAD_COVERAGE_PERCENTILE)
    passed = p10 >= min_p10_mass
    return {
        "passed": passed,
        "p10_topk_mass": p10,
        "min_p10_mass": min_p10_mass,
        "high_entropy_top_pct": high_entropy_top_pct,
        "num_active_tokens": entropy.numel(),
        "num_high_entropy_tokens": num_high,
        "high_entropy_threshold_nats": entropy[order[-1]].item(),
        "fallback_required": not passed,
        "fallback_top_k": None if passed else fallback_top_k,
    }


def _flat_grad(loss: Tensor, parameters: list[Tensor]) -> Tensor:
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    pieces = [
        torch.zeros(p.numel(), dtype=torch.float64) if g is None else g.detach().reshape(-1).double().cpu()
        for p, g in zip(parameters, grads)
    ]
    return torch.cat(pieces)


def compute_gradient_diagnostics(
    opd_loss: Tensor,
    fkl_loss: Tensor,
    parameters: Iterable[Tensor],
) -> dict[str, float]:
    """Compare the OPD and forward-KL gradients on a fixed probe batch.

    Returns the two gradient L2 norms, their ratio
    ``R_g = ||grad L_FKL|| / ||grad L_OPD||`` and their cosine similarity.
    Gradients are taken with ``torch.autograd.grad``, so parameter ``.grad``
    fields are left untouched and the graph stays usable afterwards. The ratio
    is ``inf`` when only the OPD gradient vanishes; ratio and cosine are
    ``nan`` where undefined.
    """
    params = [p for p in parameters if p.requires_grad]
    if not params:
        raise ValueError("no parameters require gradients")
    g_opd = _flat_grad(opd_loss, params)
    g_fkl = _flat_grad(fkl_loss, params)
    norm_opd = torch.linalg.norm(g_opd).item()
    norm_fkl = torch.linalg.norm(g_fkl).item()

    if norm_opd > 0.0:
        ratio = norm_fkl / norm_opd
    else:
        ratio = math.inf if norm_fkl > 0.0 else math.nan
    if norm_opd > 0.0 and norm_fkl > 0.0:
        cosine = (torch.dot(g_opd, g_fkl) / (norm_opd * norm_fkl)).item()
    else:
        cosine = math.nan
    return {
        "grad_norm_opd": norm_opd,
        "grad_norm_fkl": norm_fkl,
        "grad_norm_ratio": ratio,
        "grad_cosine_similarity": cosine,
    }
