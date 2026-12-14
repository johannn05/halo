"""CPU verification tests for the OPD / EOPD / QAD objectives and chunked LM path.

Covers verification-gate items 5 (native forward and chunked gradient
parity under soft-cap saturation), 6 (frozen teacher and sampler
distribution contract) and 7 (exact loss masking) from
``docs/preregistration.md`` section 5.3, plus the mathematical invariants of
sections 3.2-3.4.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn

import objectives
import objectives.chunked_lm as chunked_lm_module
from objectives import (
    EOPDLossOutput,
    TrainingSamplingConfig,
    apply_logit_softcapping,
    build_completion_mask,
    calibrate_tau,
    check_qad_cache_coverage_gate,
    chunked_eopd_loss,
    chunked_opd_loss,
    chunked_qad_loss,
    compute_gradient_diagnostics,
    compute_opd_advantage,
    eopd_loss,
    eopd_token_loss,
    full_vocab_entropy,
    masked_token_mean,
    opd_surrogate_loss,
    opd_token_loss,
    project_hidden_to_logits,
    qad_loss,
    sample_truncated_categorical,
    sample_untruncated_categorical,
    score_teacher_chunked,
    teacher_renormalized_topk_fkl,
    validate_training_sampling_config,
)
from quantization.ste import STEQuantizedLinear

REPO_ROOT = Path(__file__).resolve().parents[2]

VOCAB = 96
DIM = 64
MLP_DIM = 128
EOS = 1
PAD = 0
OBJECTIVES = ("opd", "eopd", "qad")


def _load_yaml(name):
    with open(REPO_ROOT / "configs" / "edgethink" / name, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


PROTOCOL = _load_yaml("protocol.yaml")
PILOT = _load_yaml("pilot.yaml")
TOY_SOFTCAP = PILOT["parity_test_calibration"]["toy_cpu_softcap_for_saturation_test"]
NATIVE_SOFTCAP = PROTOCOL["quantization"]["native_final_logit_softcapping"]


# ---------------------------------------------------------------------------
# Toy Gemma-style causal LM
# ---------------------------------------------------------------------------


class ToyDecoderLayer(nn.Module):
    def __init__(self, dim, mlp_dim, quantized):
        super().__init__()

        def projection(n_in, n_out):
            linear = nn.Linear(n_in, n_out, bias=False)
            if quantized:
                return STEQuantizedLinear.from_linear(linear, bits=3, group_size=64)
            return linear

        self.attn_norm = nn.RMSNorm(dim)
        self.mlp_norm = nn.RMSNorm(dim)
        self.q_proj = projection(dim, dim)
        self.k_proj = projection(dim, dim)
        self.v_proj = projection(dim, dim)
        self.o_proj = projection(dim, dim)
        self.gate_proj = projection(dim, mlp_dim)
        self.up_proj = projection(dim, mlp_dim)
        self.down_proj = projection(mlp_dim, dim)

    def forward(self, x):
        seq, dim = x.shape[1], x.shape[2]
        h = self.attn_norm(x)
        scores = self.q_proj(h) @ self.k_proj(h).transpose(1, 2) / math.sqrt(dim)
        future = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
        attn = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
        x = x + self.o_proj(attn @ self.v_proj(h))
        h = self.mlp_norm(x)
        return x + self.down_proj(F.gelu(self.gate_proj(h)) * self.up_proj(h))


class ToyGemma(nn.Module):
    """Two-layer causal LM with a tied, frozen LM head and a final logit soft-cap.

    ``native_forward`` is the reference full-logit path:
    ``final_norm -> lm_head -> tanh(logits / cap) * cap``.
    """

    def __init__(self, softcap, embed_std, quantized=True, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.softcap = softcap
        self.embed_tokens = nn.Embedding(VOCAB, DIM)
        nn.init.normal_(self.embed_tokens.weight, std=embed_std)
        self.layers = nn.ModuleList([ToyDecoderLayer(DIM, MLP_DIM, quantized) for _ in range(2)])
        self.final_norm = nn.RMSNorm(DIM)
        self.lm_head = nn.Linear(DIM, VOCAB, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        frozen = [self.embed_tokens, self.final_norm]
        frozen += [layer.attn_norm for layer in self.layers]
        frozen += [layer.mlp_norm for layer in self.layers]
        for module in frozen:
            for param in module.parameters():
                param.requires_grad_(False)

    def hidden_states(self, input_ids):
        """Decoder output before the final norm."""
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return x

    def pre_cap_logits(self, input_ids):
        return self.lm_head(self.final_norm(self.hidden_states(input_ids)))

    def native_forward(self, input_ids, softcap="native"):
        cap = self.softcap if softcap == "native" else softcap
        logits = self.pre_cap_logits(input_ids)
        if cap is not None:
            logits = (logits / cap).tanh() * cap
        return logits

    def trainable(self):
        return {name: p for name, p in self.named_parameters() if p.requires_grad}


# Soft-cap regimes for gate test 5. With unit-RMS hidden states the pre-cap
# logit std is about 8 * embed_std: ~1.5 for the toy cap and ~45 for cap=30.
REGIMES = {
    "cap0.5": {"softcap": TOY_SOFTCAP, "embed_std": 0.19},
    "cap30_scaled": {"softcap": NATIVE_SOFTCAP, "embed_std": 5.6},
}


def _make_ids(seed=7, batch=3, seq=23):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(2, VOCAB, (batch, seq), generator=gen)
    prompt_lengths = torch.tensor([4, 7, 5])
    ids[0, 18] = EOS  # followed by two garbage tokens, then padding
    ids[0, 21:] = PAD
    ids[2, 12] = EOS
    ids[2, 13:] = PAD
    return ids, prompt_lengths


def _make_problem(regime, behavior_noise=0.01):
    """Student, frozen teacher, perturbed behavior policy and native reference scores."""
    cfg = REGIMES[regime]
    student = ToyGemma(cfg["softcap"], cfg["embed_std"], quantized=True, seed=0)
    teacher = ToyGemma(cfg["softcap"], cfg["embed_std"], quantized=False, seed=0)
    behavior = copy.deepcopy(student)
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for param in behavior.trainable().values():
            param.add_(behavior_noise * torch.randn(param.shape, generator=gen))

    ids, prompt_lengths = _make_ids()
    targets = ids[:, 1:]
    mask = build_completion_mask(ids, prompt_lengths, EOS, PAD)

    with torch.no_grad():
        teacher_logp = F.log_softmax(teacher.native_forward(ids)[:, :-1].float(), dim=-1)
        behavior_logp = F.log_softmax(behavior.native_forward(ids)[:, :-1].float(), dim=-1)
    teacher_target = teacher_logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    behavior_target = behavior_logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    probs = teacher_logp.exp()
    entropy = -(probs * teacher_logp).sum(-1)
    top16 = teacher_logp.topk(16, dim=-1)
    top64 = teacher_logp.topk(64, dim=-1)
    return {
        "softcap": cfg["softcap"],
        "student": student,
        "teacher": teacher,
        "ids": ids,
        "targets": targets,
        "mask": mask,
        "teacher_logp": teacher_logp,
        "teacher_target": teacher_target,
        "behavior_target": behavior_target,
        "advantage": teacher_target - behavior_target,
        "entropy": entropy,
        "top16_logp": top16.values,
        "top16_idx": top16.indices,
        "top64_logp": top64.values,
        "top64_idx": top64.indices,
        "tau": calibrate_tau(entropy, mask, percentile=50.0),
        "alpha": 1.0,
        "clip_eps": 0.2,
    }


def _native_loss(model, problem, objective, softcap="native"):
    """Full-logit reference loss written directly from the protocol formulas."""
    logits = model.native_forward(problem["ids"], softcap=softcap)[:, :-1]
    logp = F.log_softmax(logits.float(), dim=-1)
    m = problem["mask"].float()
    n = m.sum()
    components = {}
    if objective in ("opd", "eopd"):
        student = logp.gather(-1, problem["targets"].unsqueeze(-1)).squeeze(-1)
        ratio = torch.exp(student - problem["behavior_target"])
        eps = problem["clip_eps"]
        adv = problem["advantage"]
        opd_t = -torch.minimum(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)
        components["opd"] = (m * opd_t).sum() / n
        components["ratio"] = ratio.detach()
    if objective == "opd":
        return components["opd"], components
    k = "16" if objective == "eopd" else "64"
    t_logp = problem[f"top{k}_logp"]
    renorm = torch.softmax(t_logp, dim=-1)
    student_topk = logp.gather(-1, problem[f"top{k}_idx"])
    fkl_t = (renorm * (renorm.log() - student_topk)).sum(-1)
    if objective == "qad":
        return (m * fkl_t).sum() / n, components
    gate = (problem["entropy"] > problem["tau"]).float()
    components["fkl"] = problem["alpha"] * (m * gate * fkl_t).sum() / n
    components["fraction"] = ((m * gate).sum() / n).item()
    high = (m * gate).bool()
    components["mass"] = t_logp.exp().sum(-1)[high].mean().item()
    return components["opd"] + components["fkl"], components


def _chunked_loss(model, problem, objective, chunk_size, softcap="native", hidden=None):
    cap = problem["softcap"] if softcap == "native" else softcap
    if hidden is None:
        hidden = model.hidden_states(problem["ids"])
    common = dict(final_norm=model.final_norm, softcap=cap, chunk_size=chunk_size)
    args = (hidden, problem["targets"], problem["mask"], model.lm_head)
    if objective == "opd":
        return chunked_opd_loss(
            *args,
            behavior_logprobs=problem["behavior_target"],
            advantage=problem["advantage"],
            clip_eps=problem["clip_eps"],
            **common,
        )
    if objective == "eopd":
        return chunked_eopd_loss(
            *args,
            behavior_logprobs=problem["behavior_target"],
            advantage=problem["advantage"],
            teacher_entropy=problem["entropy"],
            teacher_topk_logprobs=problem["top16_logp"],
            teacher_topk_indices=problem["top16_idx"],
            tau=problem["tau"],
            alpha=problem["alpha"],
            clip_eps=problem["clip_eps"],
            **common,
        )
    return chunked_qad_loss(
        *args,
        teacher_topk_logprobs=problem["top64_logp"],
        teacher_topk_indices=problem["top64_idx"],
        **common,
    )


def _scalar(loss):
    return loss.loss if isinstance(loss, EOPDLossOutput) else loss


def _make_optimizer(model):
    opt = PILOT["optimization_ranges"]
    return torch.optim.AdamW(
        model.trainable().values(),
        lr=max(opt["learning_rate"]),
        betas=tuple(opt["adam_betas"]),
        eps=opt["adam_eps"],
        weight_decay=max(opt["weight_decay"]),
    )


def _backward_and_step(model, loss):
    """Backward, snapshot gradients, take one AdamW step, snapshot weights."""
    optimizer = _make_optimizer(model)
    optimizer.zero_grad()
    loss.backward()
    grads = {name: p.grad.clone() for name, p in model.trainable().items()}
    before = {name: p.detach().clone() for name, p in model.trainable().items()}
    optimizer.step()
    after = {name: p.detach().clone() for name, p in model.trainable().items()}
    return grads, before, after


def _max_abs_diff(a, b):
    return max((a[name] - b[name]).abs().max().item() for name in a)


def _max_abs(a):
    return max(t.abs().max().item() for t in a.values())


# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------


def test_protocol_constants_match_yaml():
    obj = PROTOCOL["objectives"]
    eopd_cfg = obj["eopd"]
    cache = PROTOCOL["qad_cache"]
    opt = PILOT["optimization_ranges"]

    assert objectives.ENTROPY_UNITS == obj["entropy_units"] == "nats"
    assert objectives.LOSS_REDUCTION == obj["loss_reduction"]
    assert objectives.DEFAULT_FKL_TOP_K == eopd_cfg["fkl_top_k"] == 16
    assert eopd_cfg["renormalize_teacher_only"] and eopd_cfg["student_full_vocab_softmax"]
    assert list(objectives.ALPHA_SCHEDULE) == eopd_cfg["alpha_schedule"]
    assert objectives.DEFAULT_ALPHA == eopd_cfg["alpha_schedule"][0]
    assert eopd_cfg["tau_rule"] == f"dev_math_{objectives.TAU_PERCENTILE:.0f}th_percentile"
    assert objectives.TAU_PUBLISHED_REFERENCE_NATS == eopd_cfg["tau_published_reference_nats"]

    assert objectives.QAD_DEFAULT_TOP_K == cache["default_top_k"]
    assert objectives.QAD_FALLBACK_TOP_K == cache["fallback_top_k"]
    assert objectives.QAD_COVERAGE_MIN_P10_MASS == cache["coverage_gate_p10_min_mass"]
    assert (
        cache["coverage_gate_slice"]
        == f"dev_math_top_{objectives.QAD_COVERAGE_HIGH_ENTROPY_TOP_PCT:.0f}pct_entropy_tokens"
    )

    assert objectives.FINAL_LOGIT_SOFTCAPPING == NATIVE_SOFTCAP == 30.0
    assert objectives.DEFAULT_PPO_CLIP_EPS == opt["ppo_clip_eps"]
    assert objectives.DEFAULT_CHUNK_SIZE in opt["logit_chunk_tokens"]
    assert objectives.DEFAULT_CHUNK_SIZE == min(opt["logit_chunk_tokens"])
    assert TOY_SOFTCAP == 0.5

    # The dataclass defaults are exactly the protocol's training sampling block.
    training = PROTOCOL["sampling"]["training_opd"]
    defaults = TrainingSamplingConfig()
    for key, value in training.items():
        assert getattr(defaults, key) == value
        assert type(getattr(defaults, key)) is type(value)
    assert defaults.min_tokens == 0


# ---------------------------------------------------------------------------
# Gate test 5
# ---------------------------------------------------------------------------

LOSS_RTOL = 1e-5
GRAD_RTOL = 1e-4  # relative to the largest gradient entry
STEP_TOL_LR = 1e-3  # weight mismatch after one step on well-conditioned entries, in units of lr


def _flatten(tensors):
    return torch.cat([tensors[name].reshape(-1) for name in sorted(tensors)])


def _check_adamw_step_parity(native_grads, grads, native_after, after, lr, eps):
    """Compare weights after one AdamW step, entry by entry.

    The first Adam update is ``-lr * g / (|g| + eps)``, which is Lipschitz in
    ``g`` with constant ``lr / eps``. A gradient mismatch ``dg`` can therefore
    move an updated weight by at most ``lr * |dg| / eps`` (plus float32
    rounding of the weight itself), and that bound is only approached where
    ``|g|`` is comparable to ``eps``. Every entry must satisfy the bound, and
    entries with ``|g| >= 1e3 * eps`` must agree to ``STEP_TOL_LR * lr``.
    Returns the worst mismatch overall and on well-conditioned entries.
    """
    g = _flatten(native_grads)
    dg = (_flatten(grads) - g).abs()
    w = _flatten(native_after)
    dw = (_flatten(after) - w).abs()
    rounding = 2 * torch.finfo(torch.float32).eps * w.abs()
    assert (dw <= lr * dg / eps + rounding).all()
    well_conditioned = g.abs() >= 1e3 * eps
    assert well_conditioned.float().mean() > 0.25
    assert dw[well_conditioned].max().item() <= STEP_TOL_LR * lr
    return dw.max().item(), dw[well_conditioned].max().item()


@pytest.mark.parametrize("regime", list(REGIMES))
def test_chunked_native_gemma_parity_with_softcap_saturation(regime, record_metric):
    problem = _make_problem(regime)
    softcap = problem["softcap"]
    student, ids, mask = problem["student"], problem["ids"], problem["mask"]
    lr = max(PILOT["optimization_ranges"]["learning_rate"])
    adam_eps = PILOT["optimization_ranges"]["adam_eps"]
    assert ids.shape == (3, 23) and 0 < mask.sum() < mask.numel()

    # The regime must actually saturate tanh: |z / cap| well beyond the linear range.
    with torch.no_grad():
        pre_cap = student.pre_cap_logits(ids)
        capped = student.native_forward(ids)
    saturation = (pre_cap.abs() / softcap).mean().item()
    assert saturation > 1.0
    assert (pre_cap - capped).abs().mean().item() > 0.25 * pre_cap.abs().mean().item()
    if regime == "cap30_scaled":
        assert 30.0 < pre_cap.abs().mean().item() < 60.0
    record_metric(f"gate5[{regime}] mean |z/cap|", saturation)

    # --- teacher scoring: chunked vs native full-logit forward ---
    teacher = problem["teacher"]
    teacher_before = {name: p.detach().clone() for name, p in teacher.named_parameters()}
    for top_k, key in ((16, "top16"), (64, "top64")):
        for chunk_size in (7, 256):
            scores = score_teacher_chunked(
                teacher.hidden_states(ids),
                problem["targets"],
                teacher.lm_head,
                final_norm=teacher.final_norm,
                softcap=softcap,
                top_k=top_k,
                chunk_size=chunk_size,
            )
            for tensor in (scores.target_logprobs, scores.entropy, scores.topk_logprobs, scores.topk_mass):
                assert not tensor.requires_grad and tensor.dtype == torch.float32
            assert scores.topk_indices.shape == (3, 22, top_k)
            assert torch.allclose(scores.target_logprobs, problem["teacher_target"], rtol=1e-5, atol=1e-5)
            assert torch.allclose(scores.entropy, problem["entropy"], rtol=1e-5, atol=1e-5)
            assert torch.allclose(scores.topk_logprobs, problem[f"{key}_logp"], rtol=1e-5, atol=1e-5)
            # Indices: the native log-probs at the chunked indices are the chunked top-k values.
            at_chunked = problem["teacher_logp"].gather(-1, scores.topk_indices)
            assert torch.allclose(at_chunked, scores.topk_logprobs, rtol=1e-5, atol=1e-5)
            assert (scores.topk_indices == problem[f"{key}_idx"]).float().mean().item() > 0.99
            native_mass = problem[f"{key}_logp"].exp().sum(-1)
            assert torch.allclose(scores.topk_mass, native_mass, rtol=1e-5, atol=1e-6)
    assert all(p.grad is None for p in teacher.parameters())
    assert all(torch.equal(p, teacher_before[name]) for name, p in teacher.named_parameters())
    record_metric(
        f"gate5[{regime}] teacher max |dlogp|",
        (scores.target_logprobs - problem["teacher_target"]).abs().max().item(),
    )

    # --- losses, full parameter gradients and one optimizer step ---
    for objective in OBJECTIVES:
        native_model = copy.deepcopy(student)
        native, parts = _native_loss(native_model, problem, objective)
        native_grads, native_before, native_after = _backward_and_step(native_model, native)
        grad_scale = _max_abs(native_grads)
        assert grad_scale > 0 and all(torch.isfinite(g).all() for g in native_grads.values())
        assert _max_abs_diff(native_after, native_before) > 0.5 * lr

        if objective in ("opd", "eopd"):
            ratio = parts["ratio"][mask]
            # Both clipping branches and the interior are exercised.
            assert (ratio > 1 + problem["clip_eps"]).any()
            assert (ratio < 1 - problem["clip_eps"]).any()
            assert ((ratio - 1).abs() < problem["clip_eps"]).any()

        worst = {"loss": 0.0, "grad": 0.0, "step": 0.0, "step_well": 0.0}
        for chunk_size in (1, 7, 16, 256):
            chunked_model = copy.deepcopy(student)
            out = _chunked_loss(chunked_model, problem, objective, chunk_size)
            loss = _scalar(out)
            assert loss.item() == pytest.approx(native.item(), rel=LOSS_RTOL, abs=1e-7)
            if objective == "eopd":
                assert out.opd_loss.item() == pytest.approx(parts["opd"].item(), rel=LOSS_RTOL, abs=1e-7)
                assert out.fkl_loss.item() == pytest.approx(parts["fkl"].item(), rel=LOSS_RTOL, abs=1e-7)
                assert out.active_tokens == int(mask.sum())
                assert 0.0 < out.eopd_active_fraction < 1.0
                assert out.eopd_active_fraction == pytest.approx(parts["fraction"])
                assert out.mean_topk_mass_high_entropy == pytest.approx(parts["mass"], rel=1e-5)

            grads, before, after = _backward_and_step(chunked_model, loss)
            assert grads.keys() == native_grads.keys() and len(grads) == 14
            assert all("weight" in name for name in grads)
            grad_diff = _max_abs_diff(grads, native_grads)
            assert grad_diff <= GRAD_RTOL * grad_scale
            assert all(torch.equal(before[name], native_before[name]) for name in before)
            step_diff, step_diff_well = _check_adamw_step_parity(
                native_grads, grads, native_after, after, lr, adam_eps
            )
            worst["loss"] = max(worst["loss"], abs(loss.item() - native.item()) / abs(native.item()))
            worst["grad"] = max(worst["grad"], grad_diff / grad_scale)
            worst["step"] = max(worst["step"], step_diff / lr)
            worst["step_well"] = max(worst["step_well"], step_diff_well / lr)

        record_metric(f"gate5[{regime}] {objective} max rel loss diff", worst["loss"])
        record_metric(f"gate5[{regime}] {objective} max rel grad diff", worst["grad"])
        record_metric(f"gate5[{regime}] {objective} max step diff / lr (all entries)", worst["step"])
        record_metric(f"gate5[{regime}] {objective} max step diff / lr (|g| >= 1e3 eps)", worst["step_well"])

        # Negative control: dropping the soft-cap from the chunked path is a large error.
        no_cap = _scalar(_chunked_loss(copy.deepcopy(student), problem, objective, 7, softcap=None))
        no_cap_error = abs(no_cap.item() - native.item()) / abs(native.item())
        assert no_cap_error > 1e3 * LOSS_RTOL
        record_metric(f"gate5[{regime}] {objective} rel loss error without softcap", no_cap_error)


def test_softcap_transformation_and_projection():
    z = torch.tensor([-90.0, -45.0, -1.0, 0.0, 1.0, 45.0, 90.0])
    assert torch.equal(apply_logit_softcapping(z, 30.0), (z / 30.0).tanh() * 30.0)
    assert torch.equal(apply_logit_softcapping(z, None), z)
    assert apply_logit_softcapping(z, 30.0).abs().max() <= 30.0
    assert apply_logit_softcapping(z, 0.5).abs().max() <= 0.5
    with pytest.raises(ValueError):
        apply_logit_softcapping(z, 0.0)

    # Projection keeps the model dtype and applies norm -> head -> cap in that order.
    torch.manual_seed(0)
    head = nn.Linear(8, 12, bias=False).to(torch.bfloat16)
    norm = nn.RMSNorm(8).to(torch.bfloat16)
    hidden = torch.randn(5, 8).to(torch.bfloat16)
    logits = project_hidden_to_logits(hidden, head, norm, softcap=0.5)
    assert logits.dtype == torch.bfloat16
    assert torch.equal(logits, (head(norm(hidden)) / 0.5).tanh() * 0.5)
    assert torch.equal(project_hidden_to_logits(hidden, head, None, None), head(hidden))


# ---------------------------------------------------------------------------
# Gate test 6
# ---------------------------------------------------------------------------


def test_frozen_teacher_and_sampler_distribution_contract(record_metric):
    # --- frozen teacher through a full OPD / EOPD update ---
    for objective in ("opd", "eopd"):
        problem = _make_problem("cap0.5")
        student, teacher = problem["student"], problem["teacher"]
        ids, targets, mask, softcap = problem["ids"], problem["targets"], problem["mask"], problem["softcap"]
        behavior = copy.deepcopy(student)
        assert all(p.requires_grad for name, p in teacher.named_parameters() if "proj" in name)
        teacher_before = {name: p.detach().clone() for name, p in teacher.named_parameters()}

        scores = score_teacher_chunked(
            teacher.hidden_states(ids), targets, teacher.lm_head,
            final_norm=teacher.final_norm, softcap=softcap, top_k=16, chunk_size=7,
        )
        behavior_scores = score_teacher_chunked(
            behavior.hidden_states(ids), targets, behavior.lm_head,
            final_norm=behavior.final_norm, softcap=softcap, top_k=16, chunk_size=7,
        )
        advantage = compute_opd_advantage(scores.target_logprobs, behavior_scores.target_logprobs)
        assert not advantage.requires_grad and advantage.grad_fn is None
        assert torch.equal(advantage, scores.target_logprobs - behavior_scores.target_logprobs)
        for tensor in (scores.target_logprobs, scores.entropy, scores.topk_logprobs, scores.topk_mass):
            assert not tensor.requires_grad

        kwargs = dict(
            behavior_logprobs=behavior_scores.target_logprobs,
            advantage=advantage,
            final_norm=student.final_norm,
            softcap=softcap,
            chunk_size=7,
        )
        hidden = student.hidden_states(ids)
        if objective == "opd":
            loss = chunked_opd_loss(hidden, targets, mask, student.lm_head, **kwargs)
        else:
            loss = chunked_eopd_loss(
                hidden, targets, mask, student.lm_head,
                teacher_entropy=scores.entropy,
                teacher_topk_logprobs=scores.topk_logprobs,
                teacher_topk_indices=scores.topk_indices,
                tau=calibrate_tau(scores.entropy, mask, percentile=50.0),
                **kwargs,
            ).loss
        _, before, after = _backward_and_step(student, loss)
        assert _max_abs_diff(before, after) > 0  # the student moved

        for name, param in teacher.named_parameters():
            assert param.grad is None
            assert torch.equal(param, teacher_before[name])
        # Frozen student-side components (tied head, norms) receive no gradient either.
        assert student.lm_head.weight.grad is None and student.final_norm.weight.grad is None
        # The behavior policy that produced q_old is likewise untouched.
        assert all(p.grad is None for p in behavior.parameters())

    # --- sampling config validator ---
    training = PROTOCOL["sampling"]["training_opd"]
    assert validate_training_sampling_config(training) == TrainingSamplingConfig()
    assert validate_training_sampling_config(TrainingSamplingConfig()) == TrainingSamplingConfig()
    violations = [
        {"top_p": 0.95},
        {"top_k": 64},
        {"repetition_penalty": 1.1},
        {"min_p": 0.05},
        {"frequency_penalty": 0.1},
        {"presence_penalty": 0.1},
        {"logit_bias": {0: -1.0}},
        {"structured_outputs": True},
        {"temperature": 0.7},
        {"min_tokens": 8},
    ]
    for override in violations:
        (field,) = override
        with pytest.raises(ValueError, match=field):
            validate_training_sampling_config({**training, **override})
        with pytest.raises(ValueError, match=field):
            validate_training_sampling_config(TrainingSamplingConfig(**override))
    # The evaluation defaults are truncated and must never be used for training rollouts.
    evaluation = {k: v for k, v in PROTOCOL["sampling"]["evaluation"].items() if k != "thinking_enabled"}
    with pytest.raises(ValueError, match="top_p.*top_k"):
        validate_training_sampling_config(evaluation)
    with pytest.raises(ValueError, match="unknown"):
        validate_training_sampling_config({**training, "typical_p": 0.9})

    # --- toy-vocab sampler vs the PPO denominator ---
    vocab, num_samples = 16, 50_000
    chi2_critical = 37.70  # chi-square, 15 degrees of freedom, p = 0.001
    raw = 1.5 * torch.randn(vocab, generator=torch.Generator().manual_seed(3))
    logits = apply_logit_softcapping(raw, softcap=1.0)
    q_old = torch.softmax(logits, dim=-1)  # the PPO denominator
    assert q_old.min() > 0 and q_old.sum().item() == pytest.approx(1.0)

    def frequencies(samples):
        return torch.bincount(samples.reshape(-1), minlength=vocab).double() / samples.numel()

    def chi_square(freq):
        expected = q_old.double() * num_samples
        return (((freq * num_samples) - expected) ** 2 / expected).sum().item()

    gen = torch.Generator().manual_seed(1234)
    samples = sample_untruncated_categorical(logits, num_samples, generator=gen)
    assert samples.shape == (num_samples,)
    freq = frequencies(samples)
    max_err = (freq - q_old.double()).abs().max().item()
    assert max_err < 0.01
    assert chi_square(freq) < chi2_critical
    assert (freq > 0).all()  # full support, tail included
    record_metric("gate6 sampler max abs error", max_err)
    record_metric("gate6 sampler chi-square (df=15)", chi_square(freq))

    # Batched logits sample every row from its own distribution.
    batched = sample_untruncated_categorical(logits.expand(2, 3, vocab), 5, generator=gen)
    assert batched.shape == (2, 3, 5)

    # Negative controls: truncation zeroes the tail and breaks parity with q_old.
    for label, kwargs, kept in (("top_k=4", {"top_k": 4}, 4), ("top_p=0.95", {"top_p": 0.95}, None)):
        gen = torch.Generator().manual_seed(1234)
        truncated = frequencies(sample_truncated_categorical(logits, num_samples, generator=gen, **kwargs))
        assert (truncated == 0).any()
        if kept is not None:
            assert int((truncated > 0).sum()) == kept
            assert (truncated - q_old.double()).abs().max().item() > 0.01
        assert chi_square(truncated) > 10 * chi2_critical
        record_metric(f"gate6 sampler chi-square with {label}", chi_square(truncated))


# ---------------------------------------------------------------------------
# Gate test 7
# ---------------------------------------------------------------------------


def _masking_batch():
    p, c, g = 5, 7, 9  # prompt, completion and post-EOS garbage token ids
    rows = [
        [p, p, p, c, c, c, c, EOS, g, g, PAD, PAD],  # eos, garbage, padding
        [p, p, p, p, p, c, c, c, PAD, PAD, PAD, PAD],  # no eos, padded
        [p, p, EOS, g, g, g, g, g, PAD, PAD, PAD, PAD],  # completion is an immediate eos
        [p, p, p, p, p, p, p, p, p, p, p, p],  # prompt only
        [p, p, p, p, c, c, c, c, c, c, c, c],  # no eos, no padding
        [p, EOS, p, c, c, EOS, g, EOS, g, PAD, PAD, PAD],  # eos inside the prompt, two eos after
    ]
    prompt_lengths = torch.tensor([3, 5, 2, 12, 4, 3])
    expected = [
        [0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    ]
    return torch.tensor(rows), prompt_lengths, torch.tensor(expected, dtype=torch.bool)


def test_exact_loss_masking(record_metric):
    ids, prompt_lengths, expected = _masking_batch()
    mask = build_completion_mask(ids, prompt_lengths, EOS, PAD)
    assert mask.dtype == torch.bool and mask.shape == (6, 11)
    assert mask.int().tolist() == expected.int().tolist()
    # Without a pad id, padding after a missing eos cannot be recognised.
    no_pad = build_completion_mask(ids, prompt_lengths, EOS)
    assert no_pad[0].tolist() == expected[0].tolist()
    assert no_pad[1].int().tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    with pytest.raises(ValueError):
        build_completion_mask(ids, prompt_lengths, EOS, EOS)
    with pytest.raises(ValueError):
        build_completion_mask(ids, torch.tensor([0, 5, 2, 12, 4, 3]), EOS, PAD)
    with pytest.raises(ValueError):
        build_completion_mask(ids, torch.tensor([3, 5, 2, 13, 4, 3]), EOS, PAD)

    inactive = ~mask
    targets = ids[:, 1:]
    batch, seq_m1 = targets.shape
    gen = torch.Generator().manual_seed(21)
    model = ToyGemma(TOY_SOFTCAP, 0.19, quantized=True, seed=5)

    teacher_logp = F.log_softmax(torch.randn(batch, seq_m1, VOCAB, generator=gen), dim=-1)
    top16 = teacher_logp.topk(16, dim=-1)
    top64 = teacher_logp.topk(64, dim=-1)
    entropy = full_vocab_entropy(teacher_logp)
    base = {
        "softcap": TOY_SOFTCAP,
        "ids": ids,
        "targets": targets,
        "mask": mask,
        "behavior_target": -3.0 + 0.3 * torch.randn(batch, seq_m1, generator=gen),
        "advantage": torch.randn(batch, seq_m1, generator=gen),
        "entropy": entropy,
        "top16_logp": top16.values,
        "top16_idx": top16.indices,
        "top64_logp": top64.values,
        "top64_idx": top64.indices,
        "tau": calibrate_tau(entropy, mask, percentile=50.0),
        "alpha": 1.0,
        "clip_eps": 0.2,
    }

    # Perturb every input on prompt, padding and post-EOS positions only.
    def at_inactive(clean, garbage):
        keep = mask.reshape(batch, seq_m1, *[1] * (clean.ndim - 2))
        return torch.where(keep, clean, garbage)

    perturbed = dict(base)
    perturbed["targets"] = at_inactive(targets, torch.randint(0, VOCAB, targets.shape, generator=gen))
    perturbed["advantage"] = at_inactive(base["advantage"], torch.full_like(base["advantage"], float("nan")))
    perturbed["behavior_target"] = at_inactive(
        base["behavior_target"], torch.full_like(base["behavior_target"], float("-inf"))
    )
    perturbed["entropy"] = at_inactive(entropy, torch.full_like(entropy, float("inf")))
    for k in ("16", "64"):
        perturbed[f"top{k}_logp"] = at_inactive(
            base[f"top{k}_logp"], 50.0 * torch.randn(base[f"top{k}_logp"].shape, generator=gen)
        )
        perturbed[f"top{k}_idx"] = at_inactive(
            base[f"top{k}_idx"], torch.randint(0, VOCAB, base[f"top{k}_idx"].shape, generator=gen)
        )
    assert not torch.equal(perturbed["targets"], targets)
    assert (perturbed["entropy"] > base["tau"])[inactive].all()

    hidden_noise = torch.zeros(batch, seq_m1 + 1, DIM)
    hidden_noise[:, :-1][inactive] = 100.0 * torch.randn(int(inactive.sum()), DIM, generator=gen)
    hidden_noise[:, -1] = float("nan")  # the last hidden state predicts nothing

    def run(objective, problem, noise, chunk_size):
        local = copy.deepcopy(model)
        hidden = local.hidden_states(ids)
        if noise is not None:
            hidden = hidden + noise
        out = _chunked_loss(local, problem, objective, chunk_size, hidden=hidden)
        loss = _scalar(out)
        loss.backward()
        return loss.item(), {name: p.grad.clone() for name, p in local.trainable().items()}, out

    max_diff = 0.0
    for objective in OBJECTIVES:
        for chunk_size in (4, 256):
            clean_loss, clean_grads, clean_out = run(objective, base, None, chunk_size)
            dirty_loss, dirty_grads, dirty_out = run(objective, perturbed, hidden_noise, chunk_size)
            assert math.isfinite(clean_loss) and _max_abs(clean_grads) > 0
            assert dirty_loss == clean_loss
            for name in clean_grads:
                assert torch.equal(dirty_grads[name], clean_grads[name])
            max_diff = max(max_diff, abs(dirty_loss - clean_loss), _max_abs_diff(dirty_grads, clean_grads))
            if objective == "eopd":
                assert dirty_out.active_tokens == clean_out.active_tokens == int(mask.sum())
                assert dirty_out.eopd_active_fraction == clean_out.eopd_active_fraction
                assert dirty_out.mean_topk_mass_high_entropy == clean_out.mean_topk_mass_high_entropy

    # Full-logit API: perturbing logits on inactive positions changes nothing,
    # and those positions receive exactly zero gradient.
    logits_clean = torch.randn(batch, seq_m1, VOCAB, generator=gen)
    logits_dirty = at_inactive(logits_clean, 1e3 * torch.randn(logits_clean.shape, generator=gen))

    def run_full(objective, problem, logits):
        logits = logits.clone().requires_grad_(True)
        logp = F.log_softmax(logits, dim=-1)
        if objective == "opd":
            student = logp.gather(-1, problem["targets"].unsqueeze(-1)).squeeze(-1)
            loss = opd_surrogate_loss(student, problem["behavior_target"], problem["advantage"], mask)
        elif objective == "eopd":
            loss = eopd_loss(
                logp, problem["targets"], problem["behavior_target"], problem["advantage"],
                problem["entropy"], problem["top16_logp"], problem["top16_idx"], mask,
                tau=problem["tau"],
            ).loss
        else:
            loss = qad_loss(logp, problem["top64_logp"], problem["top64_idx"], mask)
        loss.backward()
        return loss.item(), logits.grad

    for objective in OBJECTIVES:
        clean_loss, clean_grad = run_full(objective, base, logits_clean)
        dirty_loss, dirty_grad = run_full(objective, perturbed, logits_dirty)
        assert dirty_loss == clean_loss
        assert torch.equal(dirty_grad[mask], clean_grad[mask])
        assert clean_grad[mask].abs().sum() > 0
        assert not clean_grad[inactive].any() and not dirty_grad[inactive].any()
        max_diff = max(max_diff, abs(dirty_loss - clean_loss), (dirty_grad - clean_grad).abs().max().item())
    record_metric("gate7 max loss/grad change from masked-position perturbations", max_diff)
    assert max_diff == 0.0

    # All-zero mask: exact zero loss, exact zero gradients, even with garbage everywhere.
    empty = dict(perturbed, mask=torch.zeros_like(mask))
    for objective in OBJECTIVES:
        local = copy.deepcopy(model)
        hidden = local.hidden_states(ids)
        out = _chunked_loss(local, empty, objective, 4, hidden=hidden)
        loss = _scalar(out)
        assert loss.item() == 0.0 and loss.dtype == torch.float32
        loss.backward()
        for param in local.trainable().values():
            assert param.grad is not None and not param.grad.any()
            assert torch.isfinite(param.grad).all()
        if objective == "eopd":
            assert out.active_tokens == 0 and out.eopd_active_fraction == 0.0
            assert out.opd_loss.item() == 0.0 and out.fkl_loss.item() == 0.0

        loss_full, grad_full = run_full_empty(objective, perturbed, logits_dirty, mask)
        assert loss_full == 0.0 and not grad_full.any()

    values = torch.tensor([1.0, float("nan"), 3.0])
    assert masked_token_mean(values, torch.tensor([1, 0, 1])).item() == 2.0
    assert masked_token_mean(values, torch.zeros(3)).item() == 0.0


def run_full_empty(objective, problem, logits, mask):
    """Full-logit losses with an all-zero mask."""
    zero = torch.zeros_like(mask)
    logits = logits.clone().requires_grad_(True)
    logp = F.log_softmax(logits, dim=-1)
    if objective == "opd":
        student = logp.gather(-1, problem["targets"].unsqueeze(-1)).squeeze(-1)
        loss = opd_surrogate_loss(student, problem["behavior_target"], problem["advantage"], zero)
    elif objective == "eopd":
        loss = eopd_loss(
            logp, problem["targets"], problem["behavior_target"], problem["advantage"],
            problem["entropy"], problem["top16_logp"], problem["top16_idx"], zero,
            tau=problem["tau"],
        ).loss
    else:
        loss = qad_loss(logp, problem["top64_logp"], problem["top64_idx"], zero)
    loss.backward()
    return loss.item(), logits.grad


# ---------------------------------------------------------------------------
# Mathematical invariants
# ---------------------------------------------------------------------------


def test_opd_unclipped_ratio_in_surrogate():
    eps = 0.2
    #                 r > 1+eps, A < 0   r < 1-eps, A > 0   r > 1+eps, A > 0   r < 1-eps, A < 0   interior
    ratio = torch.tensor([1.5, 0.5, 1.5, 0.5, 1.1])
    adv = torch.tensor([-1.0, 1.0, 1.0, -1.0, 2.0])
    behavior = torch.tensor([-2.0, -1.0, -0.5, -3.0, -1.5])
    student = (behavior + ratio.log()).requires_grad_(True)

    loss = opd_token_loss(student, behavior, adv, eps)
    # Pessimistic bound: the unclipped branch is active whenever it is the smaller one.
    assert torch.allclose(loss, torch.tensor([1.5, -0.5, -1.2, 0.8, -2.2]), atol=1e-6)
    loss.sum().backward()
    # d/d(ln q) of -r A is -r A on the unclipped branch and 0 on the clipped branch.
    assert torch.allclose(student.grad, torch.tensor([1.5, -0.5, 0.0, 0.0, -2.2]), atol=1e-6)

    # A ratio clipped before the surrogate gives a different loss and kills the gradient.
    buggy = -(ratio.clamp(1 - eps, 1 + eps) * adv)
    assert torch.allclose(buggy[:2], torch.tensor([1.2, -0.8]))
    assert (loss.detach()[:2] - buggy[:2]).abs().min() > 0.25
    assert torch.allclose(loss.detach()[2:], buggy[2:], atol=1e-6)

    # Advantage and behavior log-probs never carry gradient.
    adv_leaf = adv.clone().requires_grad_(True)
    behavior_leaf = behavior.clone().requires_grad_(True)
    opd_token_loss(student.detach().requires_grad_(True), behavior_leaf, adv_leaf, eps).sum().backward()
    assert adv_leaf.grad is None and behavior_leaf.grad is None

    teacher = torch.tensor([-1.0, -2.0]).requires_grad_(True)
    advantage = compute_opd_advantage(teacher, torch.tensor([-1.5, -0.5]))
    assert torch.equal(advantage, torch.tensor([0.5, -1.5])) and not advantage.requires_grad

    # Reduction: mean over active tokens only.
    mask = torch.tensor([1, 1, 0, 0, 1])
    reduced = opd_surrogate_loss(student.detach(), behavior, adv, mask, eps)
    assert reduced.item() == pytest.approx((1.5 - 0.5 - 2.2) / 3)
    with pytest.raises(ValueError):
        opd_token_loss(student, behavior, adv, clip_eps=0.0)


def test_eopd_teacher_only_topk_renormalization():
    vocab, k = 64, 16
    gen = torch.Generator().manual_seed(8)
    teacher_logp = F.log_softmax(1.5 * torch.randn(5, vocab, generator=gen), dim=-1)
    top = teacher_logp.topk(k, dim=-1)

    # Student puts most of its mass outside the teacher's top-16 set.
    student_logits = torch.randn(5, vocab, generator=gen)
    outside = torch.ones(5, vocab, dtype=torch.bool).scatter(-1, top.indices, False)
    student_logits = (student_logits + 3.0 * outside).requires_grad_(True)
    student_logp = F.log_softmax(student_logits, dim=-1)
    student_mass_in_set = student_logp.gather(-1, top.indices).exp().sum(-1)
    assert (student_mass_in_set < 0.2).all()

    fkl, mass = teacher_renormalized_topk_fkl(top.values, student_logp, top.indices)

    # Teacher renormalized over S_16 sums to one; retained mass is the raw top-16 mass.
    renorm = torch.softmax(top.values, dim=-1)
    assert torch.allclose(renorm.sum(-1), torch.ones(5), atol=1e-6)
    assert torch.allclose(renorm, top.values.exp() / top.values.exp().sum(-1, keepdim=True), atol=1e-6)
    assert torch.allclose(mass, top.values.exp().sum(-1)) and (mass < 1).all()

    expected = (renorm * (renorm.log() - student_logp.gather(-1, top.indices))).sum(-1)
    assert torch.allclose(fkl, expected, atol=1e-5)

    # Renormalizing the student over S_16 is a different, smaller quantity:
    # KL_correct = KL_student_renormalized - ln q(S_16).
    wrong = (renorm * (renorm.log() - F.log_softmax(student_logits.gather(-1, top.indices), dim=-1))).sum(-1)
    assert torch.allclose(fkl - wrong, -student_mass_in_set.log(), atol=1e-4)
    assert ((fkl - wrong) > 1.5).all()
    assert (fkl >= 0).all()

    # Already-gathered student log-probs give the same result; shape mismatches are refused.
    gathered, _ = teacher_renormalized_topk_fkl(top.values, student_logp.gather(-1, top.indices))
    assert torch.equal(gathered, fkl)
    with pytest.raises(ValueError):
        teacher_renormalized_topk_fkl(top.values, student_logp)

    # The gradient pushes student mass into the set; no gradient reaches the teacher.
    fkl.sum().backward()
    assert student_logits.grad.abs().sum() > 0

    # Zero-probability entries in the retained set are handled without NaN.
    padded = torch.cat([top.values, torch.full((5, 2), float("-inf"))], dim=-1)
    padded_idx = torch.cat([top.indices, torch.zeros(5, 2, dtype=torch.long)], dim=-1)
    fkl_padded, mass_padded = teacher_renormalized_topk_fkl(padded, student_logp.detach(), padded_idx)
    assert torch.allclose(fkl_padded, fkl.detach(), atol=1e-5) and torch.allclose(mass_padded, mass)

    # Entropy is in nats over the full vocabulary.
    assert full_vocab_entropy(torch.zeros(3, vocab)).tolist() == pytest.approx([math.log(vocab)] * 3)
    assert abs(math.log(vocab) - math.log2(vocab)) > 1.0
    partial = torch.full((vocab,), float("-inf"))
    partial[:8] = 0.0
    assert full_vocab_entropy(partial).item() == pytest.approx(math.log(8))
    one_hot = torch.full((vocab,), float("-inf"))
    one_hot[3] = 2.0
    assert full_vocab_entropy(one_hot).item() == 0.0
    assert torch.allclose(full_vocab_entropy(teacher_logp), -(teacher_logp.exp() * teacher_logp).sum(-1))

    # Gate: H_T <= tau contributes exactly zero, including H_T == tau.
    opd_t = torch.tensor([0.3, -0.2, 0.7, 0.1])
    fkl_t = torch.tensor([1.0, 2.0, 3.0, 4.0])
    entropy = torch.tensor([0.5, 0.8, 0.8000001, 2.0])
    total, gated = eopd_token_loss(opd_t, fkl_t, entropy, tau=0.8, alpha=0.5)
    assert gated.tolist() == [0.0, 0.0, 1.5, 2.0]
    assert torch.equal(total[:2], opd_t[:2])
    assert torch.equal(total, opd_t + gated)

    # Reduction: both terms share the active-token denominator.
    targets = torch.randint(0, vocab, (5,), generator=gen)
    behavior = student_logp.detach().gather(-1, targets.unsqueeze(-1)).squeeze(-1) - 0.1
    advantage = torch.randn(5, generator=gen)
    h_teacher = full_vocab_entropy(teacher_logp)
    mask = torch.tensor([1, 1, 1, 1, 0])
    tau = h_teacher[:4].sort().values[1].item()  # two of four active tokens pass the gate
    out = eopd_loss(
        student_logp.detach(), targets, behavior, advantage, h_teacher, top.values, top.indices, mask,
        tau=tau, alpha=0.5,
    )
    gate = (h_teacher > tau) & mask.bool()
    assert int(gate.sum()) == 2 and out.active_tokens == 4
    assert out.eopd_active_fraction == 0.5
    assert out.fkl_loss.item() == pytest.approx(0.5 * fkl.detach()[gate].sum().item() / 4, rel=1e-5)
    assert out.fkl_loss.item() != pytest.approx(0.5 * fkl.detach()[gate].mean().item(), rel=1e-3)
    assert out.loss.item() == pytest.approx(out.opd_loss.item() + out.fkl_loss.item())
    assert out.mean_topk_mass_high_entropy == pytest.approx(mass[gate].mean().item(), rel=1e-6)

    # With tau above every entropy the loss is exactly the OPD loss.
    closed = eopd_loss(
        student_logp.detach(), targets, behavior, advantage, h_teacher, top.values, top.indices, mask,
        tau=1e9,
    )
    student_target = student_logp.detach().gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    assert closed.fkl_loss.item() == 0.0 and closed.eopd_active_fraction == 0.0
    assert closed.loss.item() == closed.opd_loss.item()
    assert closed.opd_loss.item() == opd_surrogate_loss(student_target, behavior, advantage, mask).item()
    assert math.isnan(closed.mean_topk_mass_high_entropy)


def test_tau_calibration_qad_coverage_gate_and_grad_diagnostics():
    # --- tau: 85th percentile with linear interpolation, order-independent ---
    values = torch.arange(101, dtype=torch.float32)
    shuffled = values[torch.randperm(101, generator=torch.Generator().manual_seed(0))]
    assert calibrate_tau(values) == 85.0
    assert calibrate_tau(shuffled.reshape(1, 101)) == 85.0
    assert calibrate_tau(torch.tensor([0.0, 1.0, 2.0, 3.0])) == pytest.approx(2.55)
    assert calibrate_tau(values, percentile=50.0) == 50.0
    gen = torch.Generator().manual_seed(1)
    entropies = torch.rand(4, 50, generator=gen) * 3
    assert calibrate_tau(entropies) == pytest.approx(torch.quantile(entropies.double().reshape(-1), 0.85).item())
    mask = torch.rand(4, 50, generator=gen) > 0.3
    assert calibrate_tau(entropies, mask) == pytest.approx(torch.quantile(entropies[mask].double(), 0.85).item())
    assert calibrate_tau(entropies, mask) != calibrate_tau(entropies)
    with pytest.raises(ValueError):
        calibrate_tau(entropies, torch.zeros_like(mask))

    # --- QAD coverage gate ---
    entropy = torch.arange(100, dtype=torch.float64)  # top 15% = entropies 85..99
    high = entropy >= 85

    def gate_with(high_masses):
        mass = torch.full((100,), 0.10, dtype=torch.float64)  # low-entropy tokens must not matter
        mass[high] = torch.tensor(high_masses, dtype=torch.float64)
        return check_qad_cache_coverage_gate(entropy, mass)

    # 15 tokens: the 10th percentile sits at sorted position 1.4.
    passing = gate_with([0.50] + [0.96] * 14)
    assert passing["passed"] and not passing["fallback_required"] and passing["fallback_top_k"] is None
    assert passing["p10_topk_mass"] == pytest.approx(0.96)
    assert passing["num_active_tokens"] == 100 and passing["num_high_entropy_tokens"] == 15
    assert passing["high_entropy_threshold_nats"] == 85.0

    failing = gate_with([0.50, 0.50] + [0.96] * 13)
    assert not failing["passed"] and failing["fallback_required"] and failing["fallback_top_k"] == 128
    assert failing["p10_topk_mass"] == pytest.approx(0.50 + 0.4 * 0.46)

    assert gate_with([0.95] * 15)["passed"]  # boundary: p10 == 0.95 passes
    assert gate_with([0.951] * 15)["passed"]
    assert not gate_with([0.949] * 15)["passed"]

    # Masked-out tokens are ignored even if they have high entropy and poor coverage.
    entropy_extra = torch.cat([entropy, torch.full((30,), 500.0, dtype=torch.float64)])
    mass_extra = torch.cat([torch.full((100,), 0.99, dtype=torch.float64), torch.zeros(30, dtype=torch.float64)])
    keep = torch.cat([torch.ones(100), torch.zeros(30)])
    assert check_qad_cache_coverage_gate(entropy_extra, mass_extra, keep)["passed"]
    assert not check_qad_cache_coverage_gate(entropy_extra, mass_extra)["passed"]

    # --- gradient diagnostics on losses with known gradients ---
    w1 = torch.tensor([1.0, -2.0], requires_grad=True)
    w2 = torch.tensor([[0.5]], requires_grad=True)
    frozen = torch.tensor([3.0])
    a1, a2 = torch.tensor([3.0, 0.0]), torch.tensor([[4.0]])  # grad L_OPD = (3, 0, 4), norm 5
    b1, b2 = torch.tensor([0.0, 6.0]), torch.tensor([[8.0]])  # grad L_FKL = (0, 6, 8), norm 10
    opd = (a1 * w1).sum() + (a2 * w2).sum()
    fkl = (b1 * w1).sum() + (b2 * w2).sum()
    diag = compute_gradient_diagnostics(opd, fkl, [w1, w2, frozen])
    assert diag["grad_norm_opd"] == pytest.approx(5.0)
    assert diag["grad_norm_fkl"] == pytest.approx(10.0)
    assert diag["grad_norm_ratio"] == pytest.approx(2.0)
    assert diag["grad_cosine_similarity"] == pytest.approx(32.0 / 50.0)
    assert w1.grad is None and w2.grad is None  # .grad untouched
    (opd + fkl).backward()  # graph still usable
    assert torch.equal(w1.grad, a1 + b1)

    # Opposed and vanishing gradients.
    w = torch.tensor([1.0, 1.0], requires_grad=True)
    opposed = compute_gradient_diagnostics((2 * w).sum(), (-3 * w).sum(), [w])
    assert opposed["grad_cosine_similarity"] == pytest.approx(-1.0)
    assert opposed["grad_norm_ratio"] == pytest.approx(1.5)
    vanishing = compute_gradient_diagnostics((0 * w).sum(), w.sum(), [w])
    assert vanishing["grad_norm_ratio"] == math.inf and math.isnan(vanishing["grad_cosine_similarity"])

    # Works through the checkpointed chunked path and matches plain autograd.
    problem = _make_problem("cap0.5")
    student = problem["student"]
    out = _chunked_loss(student, problem, "eopd", 7)
    params = list(student.trainable().values())
    diag = compute_gradient_diagnostics(out.opd_loss, out.fkl_loss, params)
    _, parts = _native_loss(student, problem, "eopd")
    g_opd = torch.cat([g.reshape(-1) for g in torch.autograd.grad(parts["opd"], params, retain_graph=True)])
    g_fkl = torch.cat([g.reshape(-1) for g in torch.autograd.grad(parts["fkl"], params)])
    assert diag["grad_norm_ratio"] == pytest.approx((g_fkl.norm() / g_opd.norm()).item(), rel=1e-4)
    assert diag["grad_cosine_similarity"] == pytest.approx(
        F.cosine_similarity(g_opd, g_fkl, dim=0).item(), rel=1e-4, abs=1e-5
    )
    assert all(p.grad is None for p in params)


# ---------------------------------------------------------------------------
# Stop-token supervision, final-norm boundary, gate statistics
# ---------------------------------------------------------------------------


def _stop_token_problem():
    """Masking batch with every score an in-sync rollout would carry.

    The behavior log-probs equal the student's own, so the importance ratio
    is exactly 1 and no token is on the flat side of the PPO clip; the
    advantage is non-zero everywhere.
    """
    ids, prompt_lengths, _ = _masking_batch()
    mask = build_completion_mask(ids, prompt_lengths, EOS, PAD)
    targets = ids[:, 1:]
    gen = torch.Generator().manual_seed(33)
    model = ToyGemma(TOY_SOFTCAP, 0.19, quantized=True, seed=5)
    with torch.no_grad():
        student_logp = F.log_softmax(model.native_forward(ids)[:, :-1].float(), dim=-1)
    teacher_logp = F.log_softmax(torch.randn(*targets.shape, VOCAB, generator=gen), dim=-1)
    top16 = teacher_logp.topk(16, dim=-1)
    top64 = teacher_logp.topk(64, dim=-1)
    entropy = full_vocab_entropy(teacher_logp)
    problem = {
        "softcap": TOY_SOFTCAP,
        "ids": ids,
        "targets": targets,
        "mask": mask,
        "behavior_target": student_logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1),
        "advantage": 0.5 + torch.rand(targets.shape, generator=gen),
        "entropy": entropy,
        "top16_logp": top16.values,
        "top16_idx": top16.indices,
        "top64_logp": top64.values,
        "top64_idx": top64.indices,
        "tau": float(entropy.min()) - 1.0,  # every position is gated
        "alpha": 1.0,
        "clip_eps": 0.2,
    }
    return model, problem


def test_sampled_stop_token_is_supervised(record_metric):
    model, problem = _stop_token_problem()
    mask, targets, ids = problem["mask"], problem["targets"], problem["ids"]
    stop = mask & (targets == EOS)
    # Rows 0, 2 and 5 end on a sampled <eos>. Row 5 also has an <eos> target
    # inside its prompt and another after the first sampled one; neither is
    # active.
    assert stop.sum(dim=1).tolist() == [1, 0, 1, 0, 0, 1]
    assert ((targets == EOS) & ~mask).sum(dim=1).tolist() == [0, 0, 0, 0, 0, 2]
    prompt = torch.zeros_like(mask)
    for row, length in enumerate([3, 5, 2, 12, 4, 3]):
        prompt[row, : length - 1] = True
    padding = (targets == PAD) & ~mask
    post_stop = ~mask & ~prompt & ~padding
    assert prompt.any() and padding.any() and post_stop.any()
    assert not (prompt & mask).any()

    def parameter_grads(objective, loss_mask):
        local = copy.deepcopy(model)
        loss = _scalar(_chunked_loss(local, dict(problem, mask=loss_mask), objective, 4))
        loss.backward()
        return loss.item(), {name: p.grad.clone() for name, p in local.trainable().items()}

    def logit_grads(objective):
        logits = model.native_forward(ids)[:, :-1].float().detach().requires_grad_(True)
        logp = F.log_softmax(logits, dim=-1)
        if objective == "opd":
            student = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            loss = opd_surrogate_loss(student, problem["behavior_target"], problem["advantage"], mask)
        elif objective == "eopd":
            loss = eopd_loss(
                logp, targets, problem["behavior_target"], problem["advantage"],
                problem["entropy"], problem["top16_logp"], problem["top16_idx"], mask,
                tau=problem["tau"],
            ).loss
        else:
            loss = qad_loss(logp, problem["top64_logp"], problem["top64_idx"], mask)
        loss.backward()
        return logits.grad

    smallest = math.inf
    for objective in OBJECTIVES:
        # Per position: every sampled stop token receives gradient, and
        # prompt, post-stop and padding positions receive exactly none.
        per_position = logit_grads(objective).abs().sum(dim=-1)
        assert (per_position[stop] > 0).all()
        assert (per_position[mask] > 0).all()
        for inactive in (prompt, post_stop, padding):
            assert per_position[inactive].eq(0.0).all()
        smallest = min(smallest, per_position[stop].min().item())

        # Per parameter: a loss restricted to the stop tokens alone still
        # trains the decoder, and removing them from the mask changes the
        # gradient of the full loss.
        full_loss, full = parameter_grads(objective, mask)
        stop_loss, stop_only = parameter_grads(objective, stop)
        without_loss, without = parameter_grads(objective, mask & ~stop)
        assert math.isfinite(stop_loss) and stop_loss != 0.0
        assert all(grad.abs().sum() > 0 for grad in stop_only.values())
        assert any(not torch.equal(full[name], without[name]) for name in full)
        assert full_loss != without_loss
    record_metric("gate7 smallest |logit gradient| at a sampled stop token", smallest)

    # A second stop-token id is supervised the same way.
    second_stop = 9  # the id used for post-EOS garbage in the masking batch
    wide = build_completion_mask(ids, torch.tensor([3, 5, 2, 12, 4, 3]), [EOS, second_stop], PAD)
    assert (wide & ((targets == EOS) | (targets == second_stop))).sum(dim=1).tolist() == [1, 0, 1, 0, 0, 1]
    assert wide.sum().item() == mask.sum().item()  # each completion still ends at its first stop token


def test_final_norm_is_applied_exactly_once():
    problem = _make_problem("cap0.5")
    student = problem["student"]
    # A learned norm scale, as in the real model; with a unit scale RMSNorm
    # is idempotent and a second application would go unnoticed.
    with torch.no_grad():
        scale = 0.6 + torch.rand(DIM, generator=torch.Generator().manual_seed(4))
        student.final_norm.weight.copy_(scale)

    native, _ = _native_loss(student, problem, "opd")
    native_grads = torch.autograd.grad(native, list(student.trainable().values()))

    def opd(hidden, final_norm, model=student):
        return chunked_opd_loss(
            hidden,
            problem["targets"],
            problem["mask"],
            model.lm_head,
            behavior_logprobs=problem["behavior_target"],
            advantage=problem["advantage"],
            final_norm=final_norm,
            softcap=problem["softcap"],
            chunk_size=8,
        )

    # Pre-norm hidden states plus the norm, and post-norm hidden states
    # without it, are the same computation and both match the native forward.
    def pre_norm():
        return student.hidden_states(problem["ids"])

    def post_norm():
        return student.final_norm(pre_norm())

    from_pre = opd(pre_norm(), student.final_norm)
    from_post = opd(post_norm(), None)
    assert from_pre.item() == pytest.approx(native.item(), rel=LOSS_RTOL)
    assert from_post.item() == pytest.approx(native.item(), rel=LOSS_RTOL)
    post_grads = torch.autograd.grad(from_post, list(student.trainable().values()))
    scale_ref = max(g.abs().max().item() for g in native_grads)
    for ours, reference in zip(post_grads, native_grads):
        assert (ours - reference).abs().max().item() <= GRAD_RTOL * scale_ref

    # Applying the norm again to post-norm states is a different model.
    twice = opd(post_norm(), student.final_norm)
    assert abs(twice.item() - native.item()) > 1e-2 * abs(native.item())
    twice_grads = torch.autograd.grad(twice, list(student.trainable().values()))
    worst = max((a - b).abs().max().item() for a, b in zip(twice_grads, native_grads))
    assert worst > 100 * GRAD_RTOL * scale_ref

    # Omitting it on pre-norm states is equally wrong.
    missing = opd(pre_norm(), None)
    assert abs(missing.item() - native.item()) > 1e-2 * abs(native.item())


def test_eopd_gate_entropy_statistics_and_empty_gate_chunks(monkeypatch):
    problem = _make_problem("cap0.5")
    student, mask, entropy = problem["student"], problem["mask"], problem["entropy"]
    active = entropy[mask]
    tau = problem["tau"]
    gated, ungated = active[active > tau], active[active <= tau]
    assert gated.numel() > 0 and ungated.numel() > 0

    stats = objectives.eopd_gate_statistics(entropy, problem["top16_logp"], mask, tau)
    assert isinstance(stats, objectives.EOPDGateStatistics) and len(stats) == 6
    assert stats.active_tokens == active.numel()
    assert stats.eopd_active_fraction == gated.numel() / active.numel()
    assert stats.mean_entropy_all == pytest.approx(active.double().mean().item())
    assert stats.mean_entropy_gated == pytest.approx(gated.double().mean().item())
    assert stats.mean_entropy_ungated == pytest.approx(ungated.double().mean().item())
    assert stats.mean_entropy_ungated <= tau < stats.mean_entropy_gated
    assert stats.mean_entropy_ungated < stats.mean_entropy_all < stats.mean_entropy_gated
    weighted = (
        stats.eopd_active_fraction * stats.mean_entropy_gated
        + (1 - stats.eopd_active_fraction) * stats.mean_entropy_ungated
    )
    assert weighted == pytest.approx(stats.mean_entropy_all)

    # Values at masked positions never enter a statistic.
    dirty = torch.where(mask, entropy, torch.full_like(entropy, float("inf")))
    assert objectives.eopd_gate_statistics(dirty, problem["top16_logp"], mask, tau) == stats
    dirty = torch.where(mask, entropy, torch.full_like(entropy, float("nan")))
    assert objectives.eopd_gate_statistics(dirty, problem["top16_logp"], mask, tau)[:2] == stats[:2]

    # Degenerate gates.
    nothing = objectives.eopd_gate_statistics(entropy, problem["top16_logp"], mask, float("inf"))
    assert nothing.eopd_active_fraction == 0.0 and math.isnan(nothing.mean_entropy_gated)
    assert math.isnan(nothing.mean_topk_mass_high_entropy)
    assert nothing.mean_entropy_ungated == pytest.approx(nothing.mean_entropy_all)
    everything = objectives.eopd_gate_statistics(entropy, problem["top16_logp"], mask, -1.0)
    assert everything.eopd_active_fraction == 1.0 and math.isnan(everything.mean_entropy_ungated)
    assert everything.mean_entropy_gated == pytest.approx(everything.mean_entropy_all)
    empty = objectives.eopd_gate_statistics(entropy, problem["top16_logp"], torch.zeros_like(mask), tau)
    assert empty.active_tokens == 0 and all(math.isnan(value) for value in empty[2:])

    # Both loss paths report the same diagnostics.
    chunked = _chunked_loss(student, problem, "eopd", 4)
    logp = F.log_softmax(student.native_forward(problem["ids"])[:, :-1].float(), dim=-1)
    full = eopd_loss(
        logp, problem["targets"], problem["behavior_target"], problem["advantage"],
        entropy, problem["top16_logp"], problem["top16_idx"], mask, tau=tau,
    )
    for out in (chunked, full):
        assert (out.active_tokens, out.eopd_active_fraction) == stats[:2]
        assert out.mean_entropy_all == stats.mean_entropy_all
        assert out.mean_entropy_gated == stats.mean_entropy_gated
        assert out.mean_entropy_ungated == stats.mean_entropy_ungated

    # The forward KL is never evaluated on an empty selection. With chunks of
    # one position, every ungated position is a chunk with nothing gated.
    calls = []
    original = chunked_lm_module.teacher_renormalized_topk_fkl

    def counting(teacher_topk_logprobs, *args, **kwargs):
        calls.append(teacher_topk_logprobs.shape[0])
        return original(teacher_topk_logprobs, *args, **kwargs)

    monkeypatch.setattr(chunked_lm_module, "teacher_renormalized_topk_fkl", counting)
    single = _chunked_loss(student, problem, "eopd", 1)
    assert calls and min(calls) >= 1 and len(calls) == gated.numel()
    assert single.loss.item() == pytest.approx(full.loss.item(), rel=LOSS_RTOL)
    assert single.fkl_loss.item() == pytest.approx(full.fkl_loss.item(), rel=LOSS_RTOL)

    # No gated position at all: the forward-KL term is an exact zero that
    # still carries a graph, and the loss reduces to the OPD term.
    calls.clear()
    ungated_problem = dict(problem, tau=float("inf"))
    local = copy.deepcopy(student)
    out = _chunked_loss(local, ungated_problem, "eopd", 4)
    assert calls == []
    assert out.fkl_loss.item() == 0.0 and out.fkl_loss.dtype == torch.float32
    assert out.fkl_loss.device == out.opd_loss.device and out.loss.item() == out.opd_loss.item()
    opd_only = _chunked_loss(copy.deepcopy(student), problem, "opd", 4)
    assert out.loss.item() == pytest.approx(opd_only.item(), rel=LOSS_RTOL)
    out.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in local.trainable().values())
    assert any(p.grad.abs().sum() > 0 for p in local.trainable().values())
