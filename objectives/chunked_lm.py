"""Chunked pre-LM-head scoring and losses with the native Gemma output path.

Implements ``docs/preregistration.md`` sections 2 and 3.4.

With a 262,144-token vocabulary a full ``[seq, vocab]`` float32 logit tensor
costs about 2 GB per 2,048-token sequence. The functions here take decoder
hidden states instead, and push them through the LM head a few hundred token
positions at a time. Each chunk is wrapped in a non-reentrant gradient
checkpoint, so its logits are freed right after the forward pass and
recomputed only while that chunk is being differentiated.

Every path applies the native Gemma output transformation in the model's
dtype before a float32 ``log_softmax``:

    logits = lm_head(final_norm(hidden));  logits = tanh(logits / cap) * cap

Conventions: ``hidden_states`` is ``[batch, seq, hidden]`` for the full input
sequence. Position ``t`` predicts token ``t + 1``, so the functions drop the
last hidden state and align ``hidden[:, :-1]`` with
``target_ids = input_ids[:, 1:]``. Losses are summed over active completion
tokens across all chunks and divided once by the global active-token count.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from objectives.eopd import (
    DEFAULT_ALPHA,
    DEFAULT_FKL_TOP_K,
    EOPDLossOutput,
    eopd_gate_statistics,
    teacher_renormalized_topk_fkl,
)
from objectives.opd import DEFAULT_PPO_CLIP_EPS, opd_token_loss

FINAL_LOGIT_SOFTCAPPING = 30.0
DEFAULT_CHUNK_SIZE = 256


# ---------------------------------------------------------------------------
# Native output transformation
# ---------------------------------------------------------------------------


def apply_logit_softcapping(logits: Tensor, softcap: Optional[float] = FINAL_LOGIT_SOFTCAPPING) -> Tensor:
    """Gemma final logit soft-cap ``cap * tanh(logits / cap)``; ``None`` disables it."""
    if softcap is None:
        return logits
    if softcap <= 0:
        raise ValueError(f"softcap must be positive or None, got {softcap!r}")
    return (logits / softcap).tanh() * softcap


def project_hidden_to_logits(
    hidden: Tensor,
    lm_head: nn.Module,
    final_norm: Optional[nn.Module] = None,
    softcap: Optional[float] = FINAL_LOGIT_SOFTCAPPING,
) -> Tensor:
    """Map hidden states to soft-capped logits in the model's own dtype.

    Pass ``final_norm`` when ``hidden`` is taken before the decoder's final
    normalization; leave it ``None`` when the norm is already applied, as it
    is for the ``last_hidden_state`` of a Hugging Face backbone. Applying the
    norm twice is not a no-op once its scale differs from one. Cast the
    result to float32 before ``log_softmax``.
    """
    if final_norm is not None:
        hidden = final_norm(hidden)
    return apply_logit_softcapping(lm_head(hidden), softcap)


def _log_probs(
    hidden: Tensor,
    lm_head: nn.Module,
    final_norm: Optional[nn.Module],
    softcap: Optional[float],
) -> Tensor:
    logits = project_hidden_to_logits(hidden, lm_head, final_norm, softcap)
    return torch.log_softmax(logits.float(), dim=-1)


# ---------------------------------------------------------------------------
# Completion mask
# ---------------------------------------------------------------------------


def build_completion_mask(
    input_ids: Tensor,
    prompt_lengths: Tensor,
    eos_token_id: Union[int, Sequence[int]],
    pad_token_id: Optional[int] = None,
) -> Tensor:
    """Boolean loss mask ``[batch, seq - 1]`` aligned to ``input_ids[:, 1:]``.

    For each row the mask is true from the first generated token (sequence
    index ``prompt_length``, target position ``prompt_length - 1``) through
    the first ``<eos>`` of the completion, inclusive. It is false on prompt
    tokens, on padding, and on everything after that first ``<eos>``.

    * A completion with no ``<eos>`` (truncated rollout) is active up to its
      last token before padding.
    * A completion that starts with ``<eos>`` has exactly one active token.
    * ``prompt_length == seq`` gives an all-false row.
    * An ``<eos>`` id inside the prompt does not end the completion.

    ``eos_token_id`` is a single id or a non-empty sequence of stop-token
    ids (for example ``<eos>`` and the end-of-turn token); the completion
    ends at the first occurrence of any of them.

    ``prompt_lengths`` counts every token before the completion, including
    BOS and any left padding. ``pad_token_id`` must not be a stop token;
    otherwise a truncated rollout could not be told apart from a finished
    one.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be [batch, seq], got shape {tuple(input_ids.shape)}")
    batch, seq = input_ids.shape
    prompt_lengths = torch.as_tensor(prompt_lengths, device=input_ids.device)
    if prompt_lengths.shape != (batch,):
        raise ValueError("prompt_lengths must have one entry per sequence")
    if int(prompt_lengths.min()) < 1 or int(prompt_lengths.max()) > seq:
        raise ValueError("prompt_lengths must lie in [1, seq]")
    if isinstance(eos_token_id, bool):
        raise TypeError("eos_token_id must be an int or a sequence of ints")
    if isinstance(eos_token_id, int):
        eos_ids = [eos_token_id]
    elif isinstance(eos_token_id, Sequence) and not isinstance(eos_token_id, (str, bytes)):
        eos_ids = [int(token_id) for token_id in eos_token_id]
    else:
        raise TypeError("eos_token_id must be an int or a sequence of ints")
    if not eos_ids:
        raise ValueError("eos_token_id must name at least one stop token")
    if pad_token_id is not None and pad_token_id in eos_ids:
        raise ValueError("pad_token_id must differ from every eos_token_id")

    targets = input_ids[:, 1:]
    positions = torch.arange(seq - 1, device=input_ids.device).unsqueeze(0)
    in_completion = positions >= (prompt_lengths.unsqueeze(1) - 1)

    if len(eos_ids) == 1:
        is_eos = targets == eos_ids[0]
    else:
        is_eos = torch.isin(targets, torch.tensor(eos_ids, dtype=targets.dtype, device=targets.device))
    is_eos = is_eos & in_completion
    eos_before = is_eos.long().cumsum(dim=1) - is_eos.long()
    mask = in_completion & (eos_before == 0)
    if pad_token_id is not None:
        is_pad = (targets == pad_token_id) & in_completion
        mask &= is_pad.long().cumsum(dim=1) == 0
    return mask


# ---------------------------------------------------------------------------
# Chunked teacher scoring
# ---------------------------------------------------------------------------


@dataclass
class TeacherScores:
    """Per-position scores from a frozen model; all tensors are detached float32
    except ``topk_indices`` (int64)."""

    target_logprobs: Tensor  # [batch, seq - 1]
    entropy: Tensor  # [batch, seq - 1], full-vocabulary, nats
    topk_logprobs: Tensor  # [batch, seq - 1, top_k], full-vocabulary log-probs
    topk_indices: Tensor  # [batch, seq - 1, top_k]
    topk_mass: Tensor  # [batch, seq - 1]


def _check_chunk_size(chunk_size: int) -> None:
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")


def _shifted_hidden(hidden_states: Tensor, target_ids: Tensor) -> Tensor:
    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must be [batch, seq, hidden]")
    batch, seq, width = hidden_states.shape
    if target_ids.shape != (batch, seq - 1):
        raise ValueError(
            f"target_ids must be [batch, seq - 1] = {(batch, seq - 1)}, got {tuple(target_ids.shape)}"
        )
    return hidden_states[:, :-1, :].reshape(-1, width)


def score_teacher_chunked(
    hidden_states: Tensor,
    target_ids: Tensor,
    lm_head: nn.Module,
    *,
    final_norm: Optional[nn.Module] = None,
    softcap: Optional[float] = FINAL_LOGIT_SOFTCAPPING,
    top_k: int = DEFAULT_FKL_TOP_K,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> TeacherScores:
    """Score a frozen model on fixed prefixes without building a graph.

    Returns the log-probability of each target token, the full-vocabulary
    entropy (computed before the top-k cut), and the top-k log-probabilities,
    indices and retained mass. Also used to score the frozen behavior policy,
    whose ``target_logprobs`` are the PPO denominator.
    """
    _check_chunk_size(chunk_size)
    hidden = _shifted_hidden(hidden_states, target_ids)
    targets = target_ids.reshape(-1)
    out_target, out_entropy, out_topk, out_indices = [], [], [], []
    with torch.no_grad():
        for start in range(0, hidden.shape[0], chunk_size):
            log_probs = _log_probs(hidden[start : start + chunk_size], lm_head, final_norm, softcap)
            probs = log_probs.exp()
            plogp = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
            topk = log_probs.topk(top_k, dim=-1)
            chunk_targets = targets[start : start + chunk_size].unsqueeze(-1)
            out_target.append(log_probs.gather(-1, chunk_targets).squeeze(-1))
            out_entropy.append(-plogp.sum(dim=-1))
            out_topk.append(topk.values)
            out_indices.append(topk.indices)
    shape = target_ids.shape
    topk_logprobs = torch.cat(out_topk).reshape(*shape, top_k)
    return TeacherScores(
        target_logprobs=torch.cat(out_target).reshape(shape),
        entropy=torch.cat(out_entropy).reshape(shape),
        topk_logprobs=topk_logprobs,
        topk_indices=torch.cat(out_indices).reshape(*shape, top_k),
        topk_mass=topk_logprobs.exp().sum(dim=-1),
    )


# ---------------------------------------------------------------------------
# Chunked losses
# ---------------------------------------------------------------------------


def _chunked_masked_sums(
    hidden_states: Tensor,
    target_ids: Tensor,
    completion_mask: Tensor,
    per_token: Sequence[Tensor],
    chunk_fn: Callable[..., Tensor],
    num_sums: int,
    chunk_size: int,
) -> tuple[Tensor, int]:
    """Sum ``chunk_fn`` over active positions, one checkpointed chunk at a time.

    ``per_token`` tensors are ``[batch, seq - 1, ...]`` and are passed to
    ``chunk_fn`` after the hidden states, restricted to the chunk's active
    rows. ``chunk_fn`` returns a float32 vector of ``num_sums`` masked sums.
    Chunks with no active position are skipped, and inactive rows never enter
    the graph. Returns the summed vector and the global active-token count.
    """
    _check_chunk_size(chunk_size)
    hidden = _shifted_hidden(hidden_states, target_ids)
    if completion_mask.shape != target_ids.shape:
        raise ValueError("completion_mask must have the same shape as target_ids")
    active = completion_mask.reshape(-1).bool()
    num_positions = active.shape[0]
    flat = []
    for tensor in per_token:
        if tensor.shape[:2] != target_ids.shape:
            raise ValueError("per-token inputs must be [batch, seq - 1, ...]")
        flat.append(tensor.reshape(num_positions, *tensor.shape[2:]))

    # Empty selection keeps the result on the graph, so a batch with no active
    # token yields an exact zero loss with zero gradients.
    sums = hidden[:0].sum().float() + torch.zeros(num_sums, dtype=torch.float32, device=hidden.device)
    for start in range(0, num_positions, chunk_size):
        rows = active[start : start + chunk_size]
        if not rows.any():
            continue
        args = [tensor[start : start + chunk_size][rows] for tensor in flat]
        sums = sums + checkpoint(
            chunk_fn, hidden[start : start + chunk_size][rows], *args, use_reentrant=False
        )
    return sums, int(active.sum())


def chunked_opd_loss(
    hidden_states: Tensor,
    target_ids: Tensor,
    completion_mask: Tensor,
    lm_head: nn.Module,
    *,
    behavior_logprobs: Tensor,
    advantage: Tensor,
    final_norm: Optional[nn.Module] = None,
    softcap: Optional[float] = FINAL_LOGIT_SOFTCAPPING,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    clip_eps: float = DEFAULT_PPO_CLIP_EPS,
) -> Tensor:
    """Vanilla reverse-KL OPD loss from student pre-LM-head hidden states.

    ``behavior_logprobs`` and ``advantage`` are ``[batch, seq - 1]`` and are
    fixed for the rollout batch. Returns the scalar mean over active
    completion tokens.
    """

    def chunk_fn(hidden: Tensor, targets: Tensor, behavior: Tensor, adv: Tensor) -> Tensor:
        log_probs = _log_probs(hidden, lm_head, final_norm, softcap)
        student = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return opd_token_loss(student, behavior, adv, clip_eps).sum().reshape(1)

    sums, active_tokens = _chunked_masked_sums(
        hidden_states,
        target_ids,
        completion_mask,
        (target_ids, behavior_logprobs, advantage),
        chunk_fn,
        1,
        chunk_size,
    )
    return sums[0] / max(active_tokens, 1)


def chunked_eopd_loss(
    hidden_states: Tensor,
    target_ids: Tensor,
    completion_mask: Tensor,
    lm_head: nn.Module,
    *,
    behavior_logprobs: Tensor,
    advantage: Tensor,
    teacher_entropy: Tensor,
    teacher_topk_logprobs: Tensor,
    teacher_topk_indices: Tensor,
    tau: float,
    alpha: float = DEFAULT_ALPHA,
    final_norm: Optional[nn.Module] = None,
    softcap: Optional[float] = FINAL_LOGIT_SOFTCAPPING,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    clip_eps: float = DEFAULT_PPO_CLIP_EPS,
) -> EOPDLossOutput:
    """Published additive EOPD loss from student pre-LM-head hidden states.

    ``teacher_entropy`` is the full-vocabulary teacher entropy in nats and
    ``teacher_topk_*`` the teacher's top-16 log-probabilities and indices, all
    from :func:`score_teacher_chunked`. The OPD term and the gated forward-KL
    term share the global active-token denominator.
    """
    gate = teacher_entropy > tau

    def chunk_fn(
        hidden: Tensor,
        targets: Tensor,
        behavior: Tensor,
        adv: Tensor,
        gated: Tensor,
        topk_logprobs: Tensor,
        topk_indices: Tensor,
    ) -> Tensor:
        log_probs = _log_probs(hidden, lm_head, final_norm, softcap)
        student = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        opd = opd_token_loss(student, behavior, adv, clip_eps).sum()
        if gated.any():
            fkl, _ = teacher_renormalized_topk_fkl(
                topk_logprobs[gated], log_probs[gated], topk_indices[gated]
            )
            fkl_sum = alpha * fkl.sum()
        else:
            # No gated position in this chunk: an exact zero, without building
            # a forward-KL graph on an empty selection.
            fkl_sum = opd.new_zeros(())
        return torch.stack([opd, fkl_sum])

    sums, active_tokens = _chunked_masked_sums(
        hidden_states,
        target_ids,
        completion_mask,
        (target_ids, behavior_logprobs, advantage, gate, teacher_topk_logprobs, teacher_topk_indices),
        chunk_fn,
        2,
        chunk_size,
    )
    stats = eopd_gate_statistics(teacher_entropy, teacher_topk_logprobs, completion_mask, tau)
    denom = max(active_tokens, 1)
    opd = sums[0] / denom
    fkl = sums[1] / denom
    return EOPDLossOutput(opd + fkl, opd, fkl, *stats)


def chunked_qad_loss(
    hidden_states: Tensor,
    target_ids: Tensor,
    completion_mask: Tensor,
    lm_head: nn.Module,
    *,
    teacher_topk_logprobs: Tensor,
    teacher_topk_indices: Tensor,
    final_norm: Optional[nn.Module] = None,
    softcap: Optional[float] = FINAL_LOGIT_SOFTCAPPING,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Tensor:
    """QAD loss on teacher prefixes: top-k teacher-renormalized forward KL.

    ``teacher_topk_*`` come from the cached teacher traces (top-64, or top-128
    if the coverage gate requires it). ``target_ids`` fixes the sequence
    layout; the loss itself depends only on the cached teacher distribution.
    Returns the scalar mean over active completion tokens.
    """

    def chunk_fn(hidden: Tensor, topk_logprobs: Tensor, topk_indices: Tensor) -> Tensor:
        log_probs = _log_probs(hidden, lm_head, final_norm, softcap)
        fkl, _ = teacher_renormalized_topk_fkl(topk_logprobs, log_probs, topk_indices)
        return fkl.sum().reshape(1)

    sums, active_tokens = _chunked_masked_sums(
        hidden_states,
        target_ids,
        completion_mask,
        (teacher_topk_logprobs, teacher_topk_indices),
        chunk_fn,
        1,
        chunk_size,
    )
    return sums[0] / max(active_tokens, 1)
