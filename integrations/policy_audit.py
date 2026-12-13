"""Four-path policy consistency audit for the synchronous training loop.

Implements ``docs/preregistration.md`` sections 5.1-5.3 (gate item 8). One
cycle of the loop is

    generate (snapped policy v) -> score -> optimize (master weights)
    -> quantize -> sync weights + reset_prefix_cache() -> verify -> next rollout

and the audit separates four ways the rollout policy can drift from the
policy the trainer believes it is optimizing:

1. Shadow weights v -> quantized trainer reference v: the snapped state is
   exactly ``codes * scales`` and equals the weights used in the trainer's
   fake-quant forward.
2. Quantized trainer v -> rollout engine v: same version id, identical codes
   and scales, and matching probe distributions.
3. KV / prefix-cache invalidation: after a weight update the engine must not
   serve attention state computed under the old policy.
4. Engine v -> active rollout policy: zero staleness in synchronous mode.

Probe mismatch is judged against ``abs_tol + rel_tol * d_ref``. A bare
multiple of the initial mismatch is not used: when the initial mismatch is
zero it rejects harmless numerical noise, and when it is large it accepts
real drift.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence, Union, runtime_checkable

import torch
from torch import Tensor, nn

from objectives.opd import TrainingSamplingConfig, validate_training_sampling_config
from quantization.ste import (
    SnappedLinear,
    SnappedWeight,
    STEQuantizedLinear,
    dequantize,
    quantization_levels,
)

EXECUTION_MODE = "synchronous_first"
DEFAULT_PROBE_TOP_K = 16


# ---------------------------------------------------------------------------
# Mismatch metrics and tolerance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MismatchTolerance:
    """Tolerance ``abs_tol + rel_tol * |d_ref|`` for a mismatch statistic.

    ``d_ref`` is the reference mismatch measured on repeated fixed probes of
    an engine known to be in sync. Calibrate both terms on hardware before
    the main runs.
    """

    abs_tol: float
    rel_tol: float

    def __post_init__(self) -> None:
        if self.abs_tol < 0 or self.rel_tol < 0:
            raise ValueError("tolerances must be non-negative")

    def threshold(self, d_ref: float = 0.0) -> float:
        return self.abs_tol + self.rel_tol * abs(d_ref)

    def within(self, d_n: float, d_ref: float = 0.0) -> bool:
        return abs(d_n) <= self.threshold(d_ref)


def compute_policy_mismatch_metrics(
    trainer_logprobs: Tensor,
    engine_logprobs: Tensor,
    target_ids: Tensor,
    mask: Optional[Tensor] = None,
    top_k: int = DEFAULT_PROBE_TOP_K,
) -> dict[str, float]:
    """Compare two full-vocabulary policies on the same prefixes.

    ``trainer_logprobs`` and ``engine_logprobs`` are ``[..., vocab]``
    log-probabilities; ``target_ids`` ``[...]`` are the sampled tokens and
    ``mask`` selects the active positions (all, if omitted). Means are over
    active positions, in nats.

    ``sampled_token_logprob_mae`` / ``abs_logprob_diff_mean``
        Mean ``|ln q_trainer(y_t) - ln q_engine(y_t)|``.
    ``yu_wang_mismatch_dn`` / ``delta_logprob_mean``
        Signed mean of the same difference: the per-token
        training-inference mismatch ``d_n``. It can cancel across tokens, so
        it is always read together with the absolute mean and the KL.
    ``full_vocab_kl_nats``
        Mean ``KL(q_trainer || q_engine)`` over the full vocabulary.
    ``topk_overlap``
        Mean fraction of shared tokens between the two top-k sets.
    """
    if trainer_logprobs.shape != engine_logprobs.shape:
        raise ValueError("trainer and engine log-probs must have the same shape")
    vocab = trainer_logprobs.shape[-1]
    trainer = trainer_logprobs.detach().reshape(-1, vocab).double()
    engine = engine_logprobs.detach().reshape(-1, vocab).double()
    targets = target_ids.reshape(-1)
    if mask is not None:
        active = mask.reshape(-1).bool()
        trainer, engine, targets = trainer[active], engine[active], targets[active]
    if trainer.shape[0] == 0:
        raise ValueError("policy mismatch needs at least one active position")

    delta = (trainer - engine).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    probs = trainer.exp()
    kl_terms = torch.where(probs > 0, probs * (trainer - engine), torch.zeros_like(probs))

    k = min(top_k, vocab)
    trainer_top = trainer.topk(k, dim=-1).indices
    engine_top = engine.topk(k, dim=-1).indices
    shared = (trainer_top.unsqueeze(-1) == engine_top.unsqueeze(-2)).any(dim=-1).double().sum(dim=-1)

    abs_mean = delta.abs().mean().item()
    signed_mean = delta.mean().item()
    return {
        "num_tokens": int(trainer.shape[0]),
        "sampled_token_logprob_mae": abs_mean,
        "abs_logprob_diff_mean": abs_mean,
        "delta_logprob_mean": signed_mean,
        "yu_wang_mismatch_dn": signed_mean,
        "full_vocab_kl_nats": kl_terms.sum(dim=-1).mean().item(),
        "topk_overlap": (shared / k).mean().item(),
        "max_abs_logprob_diff": (trainer - engine).abs().max().item(),
    }


def check_mismatch_within_tolerance(
    metrics: Mapping[str, float],
    tolerance: MismatchTolerance,
    d_ref: float = 0.0,
    min_topk_overlap: float = 0.9,
) -> list[str]:
    """Return the list of tolerance violations in ``metrics`` (empty if none)."""
    threshold = tolerance.threshold(d_ref)
    failures = []
    for key in ("sampled_token_logprob_mae", "yu_wang_mismatch_dn", "full_vocab_kl_nats"):
        if not tolerance.within(metrics[key], d_ref):
            failures.append(f"{key}={metrics[key]:.3e} exceeds {threshold:.3e}")
    if metrics["topk_overlap"] < min_topk_overlap:
        failures.append(f"topk_overlap={metrics['topk_overlap']:.4f} below {min_topk_overlap:.4f}")
    return failures


def _probe_metrics(
    reference_logits: Tensor,
    engine_logits: Tensor,
    probe_ids: Tensor,
    top_k: int,
    mask: Optional[Tensor],
) -> dict[str, float]:
    """Mismatch metrics for next-token prediction on a probe batch."""
    reference = torch.log_softmax(reference_logits[:, :-1].float(), dim=-1)
    engine = torch.log_softmax(engine_logits[:, :-1].float(), dim=-1)
    return compute_policy_mismatch_metrics(reference, engine, probe_ids[:, 1:], mask, top_k)


# ---------------------------------------------------------------------------
# Rollout engine interface and reference engine
# ---------------------------------------------------------------------------


@runtime_checkable
class RolloutEngineProtocol(Protocol):
    """What the audit needs from a rollout engine."""

    version_id: int

    def snapped_layers(self) -> dict[str, SnappedWeight]:
        """Codes, scales and snapped weights currently loaded, by layer path."""

    def sync_snapped_weights(
        self,
        snapped_layers: Mapping[str, Union[SnappedWeight, SnappedLinear]],
        version_id: int,
        *,
        reset_cache: bool = True,
    ) -> None:
        """Load a new snapped policy and set its version id."""

    def reset_prefix_cache(self) -> None:
        """Drop all cached prefix / KV state."""

    def score_logits(self, input_ids: Tensor, *, use_prefix_cache: bool = True) -> Tensor:
        """Final (soft-capped) logits ``[batch, seq, vocab]`` for ``input_ids``."""


def snapshot_trainer_layers(model: nn.Module) -> dict[str, SnappedWeight]:
    """Snap every :class:`STEQuantizedLinear` in ``model``, keyed by module path."""
    return {
        name: module.snap_to_grid()
        for name, module in model.named_modules()
        if isinstance(module, STEQuantizedLinear)
    }


def build_snapped_model(trainer_model: nn.Module) -> nn.Module:
    """Frozen copy of ``trainer_model`` running on snapped weights.

    Every :class:`STEQuantizedLinear` is replaced by a :class:`SnappedLinear`
    holding its current codes, scales and snapped BF16 weight. The trainer
    model is not modified.
    """
    model = copy.deepcopy(trainer_model)
    for name, module in list(model.named_modules()):
        if isinstance(module, STEQuantizedLinear):
            parent_path, _, leaf = name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            setattr(parent, leaf, SnappedLinear.from_ste_linear(module))
    model.requires_grad_(False)
    return model.eval()


class StatefulPrefixCacheEngine:
    """Reference rollout engine with a real prefix cache.

    Wraps a causal LM whose quantized layers are :class:`SnappedLinear`.
    ``hidden_fn(input_ids)`` returns the decoder hidden states
    ``[batch, seq, hidden]`` and ``logits_fn(hidden)`` maps them to final
    logits; in a causal model the hidden state at a position depends only on
    the tokens up to it.

    Hidden states are cached per sequence, keyed by its token tuple, and kept
    across calls. A later call reuses the longest cached sequence that is a
    prefix of the query and recomputes only when some position is not
    covered. The cache is cleared by :meth:`reset_prefix_cache` only, so
    syncing new weights with ``reset_cache=False`` leaves hidden states from
    the old policy in place and they are served on the next call. That is the
    failure the cache-invalidation check must detect.

    This is a correctness reference for CPU tests, not a fast inference path.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        hidden_fn: Callable[[Tensor], Tensor],
        logits_fn: Callable[[Tensor], Tensor],
        version_id: int = 0,
    ) -> None:
        self.model = model
        self.version_id = int(version_id)
        self._hidden_fn = hidden_fn
        self._logits_fn = logits_fn
        self._layers = {
            name: module for name, module in model.named_modules() if isinstance(module, SnappedLinear)
        }
        if not self._layers:
            raise ValueError("engine model has no SnappedLinear layers")
        self._cache: dict[tuple[int, ...], Tensor] = {}
        self.cache_hits = 0
        self.forward_calls = 0

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def snapped_layers(self) -> dict[str, SnappedWeight]:
        return {name: layer.snapshot() for name, layer in self._layers.items()}

    def sync_snapped_weights(
        self,
        snapped_layers: Mapping[str, Union[SnappedWeight, SnappedLinear]],
        version_id: int,
        *,
        reset_cache: bool = True,
    ) -> None:
        if set(snapped_layers) != set(self._layers):
            raise ValueError("synced layer set does not match the engine's layers")
        with torch.no_grad():
            for name, layer in self._layers.items():
                snap = snapped_layers[name]
                if isinstance(snap, SnappedLinear):
                    snap = snap.snapshot()
                if (snap.bits, snap.group_size) != (layer.bits, layer.group_size):
                    raise ValueError(f"{name}: quantization grid changed during sync")
                layer.codes.copy_(snap.codes)
                layer.scales.copy_(snap.scales)
                layer.snapped_weight.copy_(snap.snapped_weight)
        self.version_id = int(version_id)
        if reset_cache:
            self.reset_prefix_cache()

    def reset_prefix_cache(self) -> None:
        self._cache.clear()

    def _longest_cached_prefix(self, row: tuple[int, ...]) -> tuple[int, Optional[Tensor]]:
        for length in range(len(row), 0, -1):
            hidden = self._cache.get(row[:length])
            if hidden is not None:
                return length, hidden
        return 0, None

    @torch.no_grad()
    def score_logits(self, input_ids: Tensor, *, use_prefix_cache: bool = True) -> Tensor:
        if not use_prefix_cache:
            self.forward_calls += 1
            return self._logits_fn(self._hidden_fn(input_ids))

        rows = [tuple(row) for row in input_ids.tolist()]
        cached = [self._longest_cached_prefix(row) for row in rows]
        if all(length == len(row) for (length, _), row in zip(cached, rows)):
            hidden = torch.stack([state for _, state in cached])
        else:
            self.forward_calls += 1
            hidden = self._hidden_fn(input_ids).clone()
            for index, (length, state) in enumerate(cached):
                if length:
                    hidden[index, :length] = state[:length]
        self.cache_hits += sum(1 for length, _ in cached if length)
        for index, row in enumerate(rows):
            self._cache[row] = hidden[index].clone()
        return self._logits_fn(hidden)


# ---------------------------------------------------------------------------
# Checksums
# ---------------------------------------------------------------------------


def _tensor_bytes(tensor: Tensor) -> bytes:
    """Raw little-endian bytes of a tensor's values, independent of device."""
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    return flat.view(torch.uint8).numpy().tobytes()


def _hash_field(digest: Any, value: Union[str, bytes]) -> None:
    """Feed one length-prefixed field, so field boundaries cannot be confused."""
    data = value.encode("utf-8") if isinstance(value, str) else value
    digest.update(len(data).to_bytes(8, "little"))
    digest.update(data)


def compute_weight_grid_checksum(
    snapped_layers: Mapping[str, Union[SnappedWeight, SnappedLinear]],
) -> str:
    """SHA-256 of a snapped policy: every layer's grid, codes and scales.

    Layers are hashed in sorted name order as ``(name, bits, group_size,
    code shape, int8 code bytes, bfloat16 scale bytes)``. Two policies have
    the same checksum exactly when they hold the same layers with identical
    codes and scales, so one string compares a trainer's snapped state with
    what an engine reports having loaded. The snapped BF16 weight is a
    function of codes and scales and is not hashed.
    """
    digest = hashlib.sha256()
    _hash_field(digest, f"layers={len(snapped_layers)}")
    for name in sorted(snapped_layers):
        snap = snapped_layers[name]
        if isinstance(snap, SnappedLinear):
            snap = snap.snapshot()
        if snap.codes.dtype != torch.int8 or snap.scales.dtype != torch.bfloat16:
            raise ValueError(f"{name}: codes must be int8 and scales bfloat16")
        _hash_field(digest, name)
        _hash_field(digest, f"bits={snap.bits};group_size={snap.group_size};shape={tuple(snap.codes.shape)}")
        _hash_field(digest, _tensor_bytes(snap.codes))
        _hash_field(digest, _tensor_bytes(snap.scales))
    return digest.hexdigest()


def compute_parameter_checksum(model: nn.Module) -> str:
    """SHA-256 over every parameter of ``model``: name, dtype, shape and bytes.

    Parameters are hashed in sorted name order. Tied parameters appear once,
    under the name ``named_parameters`` reports. Buffers are not included.
    The checksum is taken on the stored dtype, so a BF16 model and its
    float32 copy differ.
    """
    digest = hashlib.sha256()
    parameters = dict(model.named_parameters())
    _hash_field(digest, f"parameters={len(parameters)}")
    for name in sorted(parameters):
        param = parameters[name]
        _hash_field(digest, name)
        _hash_field(digest, f"dtype={param.dtype};shape={tuple(param.shape)}")
        _hash_field(digest, _tensor_bytes(param))
    return digest.hexdigest()


def verify_frozen_teacher_checksum(teacher_model: nn.Module, expected_checksum: str) -> dict[str, Any]:
    """Check that the teacher is frozen and unchanged since it was recorded.

    Passes when the parameter checksum equals ``expected_checksum``, no
    parameter requires gradients, and no parameter holds a gradient. Record
    the expected value once, right after loading the teacher, and re-check it
    at every checkpoint milestone.
    """
    checksum = compute_parameter_checksum(teacher_model)
    trainable = sorted(name for name, p in teacher_model.named_parameters() if p.requires_grad)
    with_grad = sorted(name for name, p in teacher_model.named_parameters() if p.grad is not None)
    failures = []
    if checksum != expected_checksum:
        failures.append("teacher parameter checksum differs from the recorded value")
    if trainable:
        failures.append(f"{len(trainable)} teacher parameter(s) require gradients")
    if with_grad:
        failures.append(f"{len(with_grad)} teacher parameter(s) hold a gradient")
    return {
        "passed": not failures,
        "checksum": checksum,
        "expected_checksum": expected_checksum,
        "checksum_match": checksum == expected_checksum,
        "trainable_parameters": trainable,
        "parameters_with_grad": with_grad,
        "failures": failures,
    }


def verify_sampling_and_stop_parity(
    trainer_sampling: Union[TrainingSamplingConfig, Mapping[str, Any]],
    engine_sampling: Union[TrainingSamplingConfig, Mapping[str, Any]],
    trainer_stop_ids: Sequence[int],
    engine_stop_ids: Sequence[int],
) -> dict[str, Any]:
    """Trainer and rollout engine must sample and stop identically.

    Both sampling configurations must be the untruncated training
    configuration (temperature 1, no top-p / top-k cut, no logit processor)
    and equal to each other. Both stop-token lists must be non-empty, free of
    duplicates and equal as sets. The engine's list decides where a rollout
    ends and the trainer's list where the loss mask ends; if they differ, the
    final supervised token is not the token the engine stopped on.
    """
    failures: list[str] = []
    validated = {}
    for side, config in (("trainer", trainer_sampling), ("engine", engine_sampling)):
        try:
            validated[side] = asdict(validate_training_sampling_config(config))
        except ValueError as error:
            failures.append(f"{side} sampling is not the untruncated training configuration: {error}")
    untruncated = len(validated) == 2
    sampling_match = untruncated and validated["trainer"] == validated["engine"]
    if untruncated and not sampling_match:
        failures.append("trainer and engine sampling configurations differ")

    stops = {}
    for side, ids in (("trainer", trainer_stop_ids), ("engine", engine_stop_ids)):
        values = [int(token_id) for token_id in ids]
        if not values:
            failures.append(f"{side} stop-token list is empty")
        if len(set(values)) != len(values):
            failures.append(f"{side} stop-token list has duplicates")
        stops[side] = sorted(set(values))
    stop_match = bool(stops["trainer"]) and stops["trainer"] == stops["engine"]
    if stops["trainer"] != stops["engine"]:
        only_trainer = sorted(set(stops["trainer"]) - set(stops["engine"]))
        only_engine = sorted(set(stops["engine"]) - set(stops["trainer"]))
        failures.append(f"stop-token ids differ: trainer only {only_trainer}, engine only {only_engine}")
    return {
        "passed": not failures,
        "both_untruncated": untruncated,
        "sampling_match": sampling_match,
        "stop_ids_match": stop_match,
        "trainer_stop_ids": stops["trainer"],
        "engine_stop_ids": stops["engine"],
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# The four paths
# ---------------------------------------------------------------------------


def audit_shadow_to_quantized_reference(trainer_model: nn.Module) -> dict[str, Any]:
    """Path 1: master shadow weights -> quantized trainer reference.

    For every quantized layer: codes are int8 within the grid bounds, scales
    are bfloat16, and the snapped weight equals ``codes * scales`` exactly.
    For BF16 masters the snapped weight must also equal the live fake-quant
    weight bit for bit.
    """
    failures: list[str] = []
    num_layers = 0
    live_checked = 0
    with torch.no_grad():
        for name, module in trainer_model.named_modules():
            if not isinstance(module, STEQuantizedLinear):
                continue
            num_layers += 1
            snap = module.snap_to_grid()
            q_min, q_max = quantization_levels(snap.bits)
            if snap.codes.dtype != torch.int8 or snap.scales.dtype != torch.bfloat16:
                failures.append(f"{name}: unexpected code or scale dtype")
            if int(snap.codes.min()) < q_min or int(snap.codes.max()) > q_max:
                failures.append(f"{name}: codes outside [{q_min}, {q_max}]")
            if not torch.equal(snap.snapped_weight, dequantize(snap.codes, snap.scales, snap.group_size)):
                failures.append(f"{name}: snapped weight is not codes * scales")
            if module.weight.dtype == torch.bfloat16:
                live_checked += 1
                if not torch.equal(module.quantized_weight(), snap.snapped_weight):
                    failures.append(f"{name}: live fake-quant weight differs from snapped weight")
    if num_layers == 0:
        failures.append("trainer model has no quantized layers")
    return {
        "passed": not failures,
        "num_layers": num_layers,
        "num_live_bf16_checks": live_checked,
        "failures": failures,
    }


def audit_trainer_to_engine(
    trainer_model: nn.Module,
    engine: RolloutEngineProtocol,
    *,
    expected_version_id: int,
    probe_ids: Tensor,
    trainer_score_fn: Callable[[Tensor], Tensor],
    tolerance: MismatchTolerance,
    d_ref: float = 0.0,
    top_k: int = DEFAULT_PROBE_TOP_K,
    min_topk_overlap: float = 0.9,
    probe_mask: Optional[Tensor] = None,
) -> dict[str, Any]:
    """Path 2: quantized trainer reference -> rollout engine, same version.

    Checks the engine's version id, exact equality of every layer's codes and
    BF16 scales with the trainer's snapped state, the weight-grid checksums
    of both sides, and probe mismatch metrics against the calibrated
    tolerance. The probe is scored without the prefix cache so that this path
    isolates weight and numerical agreement.
    """
    failures: list[str] = []
    version_match = engine.version_id == expected_version_id
    if not version_match:
        failures.append(f"engine version {engine.version_id} != expected {expected_version_id}")

    trainer_layers = snapshot_trainer_layers(trainer_model)
    engine_layers = engine.snapped_layers()
    mismatched_layers: list[str] = []
    if set(trainer_layers) != set(engine_layers):
        failures.append("trainer and engine quantized layer sets differ")
    for name in sorted(set(trainer_layers) & set(engine_layers)):
        ours, theirs = trainer_layers[name], engine_layers[name]
        same = (
            theirs.codes.dtype == torch.int8
            and theirs.scales.dtype == torch.bfloat16
            and torch.equal(ours.codes, theirs.codes)
            and torch.equal(ours.scales, theirs.scales)
        )
        if not same:
            mismatched_layers.append(name)
    if mismatched_layers:
        failures.append(f"codes or scales differ in {len(mismatched_layers)} layer(s)")
    trainer_checksum = compute_weight_grid_checksum(trainer_layers)
    try:
        engine_checksum: Optional[str] = compute_weight_grid_checksum(engine_layers)
    except ValueError:
        engine_checksum = None
    checksum_match = trainer_checksum == engine_checksum
    if not checksum_match:
        failures.append("weight-grid checksum differs between trainer and engine")

    with torch.no_grad():
        metrics = _probe_metrics(
            trainer_score_fn(probe_ids),
            engine.score_logits(probe_ids, use_prefix_cache=False),
            probe_ids,
            top_k,
            probe_mask,
        )
    failures.extend(check_mismatch_within_tolerance(metrics, tolerance, d_ref, min_topk_overlap))
    return {
        "passed": not failures,
        "engine_version_id": engine.version_id,
        "expected_version_id": expected_version_id,
        "version_match": version_match,
        "codes_scales_exact": not mismatched_layers and set(trainer_layers) == set(engine_layers),
        "mismatched_layers": mismatched_layers,
        "trainer_grid_checksum": trainer_checksum,
        "engine_grid_checksum": engine_checksum,
        "grid_checksum_match": checksum_match,
        "metrics": metrics,
        "mismatch_threshold": tolerance.threshold(d_ref),
        "failures": failures,
    }


def verify_kv_cache_invalidation(
    trainer_score_fn: Callable[[Tensor], Tensor],
    engine: RolloutEngineProtocol,
    sync_fn: Callable[[], None],
    probe_ids: Tensor,
    *,
    tolerance: MismatchTolerance,
    d_ref: float = 0.0,
    top_k: int = DEFAULT_PROBE_TOP_K,
    min_topk_overlap: float = 0.9,
    probe_mask: Optional[Tensor] = None,
) -> dict[str, Any]:
    """Path 3: no stale KV / prefix cache after a deliberate weight update.

    1. Score ``probe_ids`` on the engine at the current policy, which fills
       its prefix cache.
    2. Call ``sync_fn()``. It must move the engine to the updated policy:
       sync the new snapped weights and reset the prefix cache.
    3. Score the identical probe again, with the cache enabled.

    The check passes when (a) the engine's log-probs changed between the two
    scorings, and (b) the second scoring matches ``trainer_score_fn`` (the
    updated quantized trainer reference) within tolerance. An engine that
    still serves cached state from the old policy fails both.
    """
    with torch.no_grad():
        before = engine.score_logits(probe_ids, use_prefix_cache=True)
        version_before = engine.version_id
        sync_fn()
        after = engine.score_logits(probe_ids, use_prefix_cache=True)
        reference = trainer_score_fn(probe_ids)

    change = _probe_metrics(before, after, probe_ids, top_k, probe_mask)
    stale = _probe_metrics(reference, after, probe_ids, top_k, probe_mask)
    policy_changed = change["max_abs_logprob_diff"] > 0.0

    failures = check_mismatch_within_tolerance(stale, tolerance, d_ref, min_topk_overlap)
    if not policy_changed:
        failures.append("engine log-probs did not change across the weight update")
    return {
        "passed": not failures,
        "policy_changed": policy_changed,
        "version_before": version_before,
        "version_after": engine.version_id,
        "change_metrics": change,
        "stale_metrics": stale,
        "mismatch_threshold": tolerance.threshold(d_ref),
        "failures": failures,
    }


def audit_staleness(
    engine: RolloutEngineProtocol,
    *,
    trainer_version: int,
    max_staleness: int = 0,
    in_flight_requests: int = 0,
) -> dict[str, Any]:
    """Path 4: the engine must be rolling out the trainer's current policy.

    ``staleness = trainer_version - engine.version_id``. Synchronous mode
    allows none, in either direction.

    ``in_flight_requests`` is the number of generation requests the engine
    still had running when the version changed. In synchronous mode it must
    be zero: a request that spans a weight update produces one trajectory
    under two policies, and its behavior log-probs no longer describe the
    policy that sampled every token. Drain the engine before the swap.
    """
    if in_flight_requests < 0:
        raise ValueError("in_flight_requests must be non-negative")
    synchronous = max_staleness == 0
    staleness = trainer_version - engine.version_id
    failures = []
    if not 0 <= staleness <= max_staleness:
        failures.append(f"staleness {staleness} outside [0, {max_staleness}]")
    if synchronous and in_flight_requests != 0:
        failures.append(f"{in_flight_requests} request(s) in flight across the version swap")
    return {
        "passed": not failures,
        "execution_mode": EXECUTION_MODE if synchronous else "bounded_staleness",
        "trainer_version": trainer_version,
        "engine_version_id": engine.version_id,
        "staleness": staleness,
        "max_staleness": max_staleness,
        "in_flight_requests": in_flight_requests,
        "requests_drained": in_flight_requests == 0,
        "failures": failures,
    }


def run_four_path_policy_audit(
    trainer_model: nn.Module,
    engine: RolloutEngineProtocol,
    *,
    trainer_version: int,
    probe_ids: Tensor,
    trainer_score_fn: Callable[[Tensor], Tensor],
    tolerance: MismatchTolerance,
    cache_invalidation: Optional[Mapping[str, Any]] = None,
    expected_version_id: Optional[int] = None,
    d_ref: float = 0.0,
    top_k: int = DEFAULT_PROBE_TOP_K,
    min_topk_overlap: float = 0.9,
    probe_mask: Optional[Tensor] = None,
    in_flight_requests: int = 0,
) -> dict[str, Any]:
    """Run all four paths after a sync and return a JSON-serializable report.

    ``trainer_score_fn(probe_ids)`` returns final logits from the quantized
    trainer reference at ``trainer_version``. ``cache_invalidation`` is the
    report of :func:`verify_kv_cache_invalidation` for the sync that produced
    this version; path 3 needs a weight update, so it is run around the sync
    and passed in here. Without it path 3 is reported as not run and the
    audit does not pass. ``in_flight_requests`` is the number of requests the
    engine had running across that sync, checked in path 4.
    """
    if expected_version_id is None:
        expected_version_id = trainer_version
    path1 = audit_shadow_to_quantized_reference(trainer_model)
    path2 = audit_trainer_to_engine(
        trainer_model,
        engine,
        expected_version_id=expected_version_id,
        probe_ids=probe_ids,
        trainer_score_fn=trainer_score_fn,
        tolerance=tolerance,
        d_ref=d_ref,
        top_k=top_k,
        min_topk_overlap=min_topk_overlap,
        probe_mask=probe_mask,
    )
    if cache_invalidation is None:
        path3: dict[str, Any] = {
            "passed": False,
            "run": False,
            "failures": ["cache invalidation check was not run for this sync"],
        }
    else:
        path3 = {"run": True, **cache_invalidation}
    path4 = audit_staleness(engine, trainer_version=trainer_version, in_flight_requests=in_flight_requests)

    paths = {
        "path1_shadow_to_quantized_reference": path1,
        "path2_trainer_to_engine": path2,
        "path3_kv_cache_invalidation": path3,
        "path4_staleness": path4,
    }
    return {
        "passed": all(report["passed"] for report in paths.values()),
        "execution_mode": EXECUTION_MODE,
        "trainer_version": trainer_version,
        "failed_paths": [name for name, report in paths.items() if not report["passed"]],
        **paths,
    }
