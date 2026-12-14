"""CPU verification tests for the optimizer, checkpoints and policy audit.

Covers verification-gate items 8 (sync, version and KV-cache invalidation)
and 9 (update and checkpoint resume) from ``docs/preregistration.md``
section 5.3, plus the stochastic-rounding optimizer and the warm-start fork
rule of section 4.1.
"""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from integrations import (
    MismatchTolerance,
    RolloutEngineProtocol,
    StatefulPrefixCacheEngine,
    audit_staleness,
    audit_trainer_to_engine,
    build_snapped_model,
    check_mismatch_within_tolerance,
    compute_parameter_checksum,
    compute_policy_mismatch_metrics,
    compute_weight_grid_checksum,
    run_four_path_policy_audit,
    snapshot_trainer_layers,
    verify_frozen_teacher_checksum,
    verify_kv_cache_invalidation,
    verify_sampling_and_stop_parity,
)
from objectives import (
    TrainingSamplingConfig,
    build_completion_mask,
    calibrate_tau,
    chunked_eopd_loss,
    compute_opd_advantage,
    project_hidden_to_logits,
    score_teacher_chunked,
)
from quantization import (
    AdamWBF16,
    STEQuantizedLinear,
    SnappedLinear,
    build_cosine_warmup_scheduler,
    capture_rng_state,
    compute_dynamic_grid_telemetry,
    export_snapped_checkpoint,
    fork_from_warm_start,
    load_snapped_checkpoint,
    load_training_checkpoint,
    restore_rng_state,
    save_training_checkpoint,
    snap_weight,
    stochastic_round_bf16,
)
from quantization import optim as optim_module

REPO_ROOT = Path(__file__).resolve().parents[2]
with open(REPO_ROOT / "configs" / "edgethink" / "pilot.yaml", encoding="utf-8") as _handle:
    PILOT = yaml.safe_load(_handle)
with open(REPO_ROOT / "configs" / "edgethink" / "protocol.yaml", encoding="utf-8") as _handle:
    PROTOCOL = yaml.safe_load(_handle)

VOCAB = 96
DIM = 64
MLP_DIM = 128
EOS = 1
PAD = 0
BITS = 3
GROUP_SIZE = 64
SOFTCAP = PILOT["parity_test_calibration"]["toy_cpu_softcap_for_saturation_test"]

# Toy training settings. The learning rate is far above the pilot range so
# that a handful of steps visibly moves BF16 weights and W3 codes.
TOY_LR = 1e-3
TOTAL_STEPS = 20
WARMUP_STEPS = 2
BATCH, SEQ, PROMPT_LEN = 4, 16, 4


# ---------------------------------------------------------------------------
# BF16 toy Gemma-style causal LM
# ---------------------------------------------------------------------------


class ToyDecoderLayer(nn.Module):
    def __init__(self, quantized):
        super().__init__()

        def projection(n_in, n_out):
            linear = nn.Linear(n_in, n_out, bias=False)
            if quantized:
                return STEQuantizedLinear.from_linear(linear, bits=BITS, group_size=GROUP_SIZE)
            return linear

        self.attn_norm = nn.RMSNorm(DIM)
        self.mlp_norm = nn.RMSNorm(DIM)
        self.q_proj = projection(DIM, DIM)
        self.k_proj = projection(DIM, DIM)
        self.v_proj = projection(DIM, DIM)
        self.o_proj = projection(DIM, DIM)
        self.gate_proj = projection(DIM, MLP_DIM)
        self.up_proj = projection(DIM, MLP_DIM)
        self.down_proj = projection(MLP_DIM, DIM)

    def forward(self, x):
        seq = x.shape[1]
        h = self.attn_norm(x)
        scores = self.q_proj(h) @ self.k_proj(h).transpose(1, 2) / math.sqrt(DIM)
        future = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
        attn = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
        x = x + self.o_proj(attn @ self.v_proj(h))
        h = self.mlp_norm(x)
        return x + self.down_proj(F.gelu(self.gate_proj(h)) * self.up_proj(h))


class ToyGemma(nn.Module):
    """Two-layer BF16 causal LM: tied frozen LM head, final norm, logit soft-cap."""

    def __init__(self, quantized=True, seed=0):
        super().__init__()
        generator_state = torch.get_rng_state()
        torch.manual_seed(seed)
        self.embed_tokens = nn.Embedding(VOCAB, DIM)
        nn.init.normal_(self.embed_tokens.weight, std=0.19)
        self.layers = nn.ModuleList([ToyDecoderLayer(quantized) for _ in range(2)])
        self.final_norm = nn.RMSNorm(DIM)
        self.lm_head = nn.Linear(DIM, VOCAB, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        torch.set_rng_state(generator_state)  # construction leaves the global RNG untouched
        self.to(torch.bfloat16)
        for name, param in self.named_parameters():
            param.requires_grad_("proj" in name)

    def hidden_states(self, input_ids):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return x

    def project(self, hidden):
        return project_hidden_to_logits(hidden, self.lm_head, self.final_norm, SOFTCAP)

    def native_forward(self, input_ids):
        return self.project(self.hidden_states(input_ids))

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]

    def masters(self):
        return {name: p.detach().clone() for name, p in self.named_parameters() if p.requires_grad}


def _make_optimizer(model, seed=42):
    opt = PILOT["optimization_ranges"]
    return AdamWBF16(
        model.trainable(),
        lr=TOY_LR,
        betas=tuple(opt["adam_betas"]),
        eps=opt["adam_eps"],
        weight_decay=max(opt["weight_decay"]),
        seed=seed,
    )


def _make_scheduler(optimizer):
    return build_cosine_warmup_scheduler(optimizer, total_steps=TOTAL_STEPS, warmup_steps=WARMUP_STEPS)


def _eopd_loss(student, teacher, ids):
    """EOPD loss on ``ids`` with the current student as the behavior policy."""
    targets = ids[:, 1:]
    mask = build_completion_mask(ids, torch.full((ids.shape[0],), PROMPT_LEN), EOS, PAD)
    score = dict(softcap=SOFTCAP, top_k=16, chunk_size=8)
    teacher_scores = score_teacher_chunked(
        teacher.hidden_states(ids), targets, teacher.lm_head, final_norm=teacher.final_norm, **score
    )
    behavior_scores = score_teacher_chunked(
        student.hidden_states(ids), targets, student.lm_head, final_norm=student.final_norm, **score
    )
    return chunked_eopd_loss(
        student.hidden_states(ids),
        targets,
        mask,
        student.lm_head,
        behavior_logprobs=behavior_scores.target_logprobs,
        advantage=compute_opd_advantage(teacher_scores.target_logprobs, behavior_scores.target_logprobs),
        teacher_entropy=teacher_scores.entropy,
        teacher_topk_logprobs=teacher_scores.topk_logprobs,
        teacher_topk_indices=teacher_scores.topk_indices,
        tau=calibrate_tau(teacher_scores.entropy, mask, percentile=50.0),
        final_norm=student.final_norm,
        softcap=SOFTCAP,
        chunk_size=8,
    ).loss


def _train_step(student, teacher, optimizer, scheduler=None):
    """One update on a batch drawn from the global torch RNG. Returns the loss."""
    ids = torch.randint(2, VOCAB, (BATCH, SEQ))
    loss = _eopd_loss(student, teacher, ids)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    return loss.item()


def _moments(optimizer):
    return [
        (optimizer.state[p]["step"], optimizer.state[p]["exp_avg"], optimizer.state[p]["exp_avg_sq"])
        for group in optimizer.param_groups
        for p in group["params"]
    ]


def _assert_snapshots_equal(a, b):
    assert a.keys() == b.keys() and len(a) == 14
    for name in a:
        assert a[name].scales.dtype == torch.bfloat16 and a[name].codes.dtype == torch.int8
        assert torch.equal(a[name].codes, b[name].codes)
        assert torch.equal(a[name].scales, b[name].scales)
        assert torch.equal(a[name].snapped_weight, b[name].snapped_weight)


# ---------------------------------------------------------------------------
# Stochastic rounding and the optimizer
# ---------------------------------------------------------------------------


def test_adamw_bf16_stochastic_rounding_unbiased_and_small_steps(record_metric):
    # --- unbiased for both signs, across magnitudes ---
    values = torch.tensor(
        [1.003, -0.7312, 3.14159e-5, -123.456, 0.1, -1.0e-3, 6.02e23, -1.7e-30, 0.999, -1.0001],
        dtype=torch.float32,
    )
    draws = 20_000
    gen = torch.Generator().manual_seed(2026)
    rounded = stochastic_round_bf16(values.expand(draws, -1), generator=gen)
    assert rounded.dtype == torch.bfloat16 and rounded.shape == (draws, values.numel())

    toward_zero = (values.view(torch.int32) & -65536).view(torch.float32)
    away_from_zero = ((values.view(torch.int32) & -65536) + 65536).view(torch.float32)
    samples = rounded.float()
    assert ((samples == toward_zero) | (samples == away_from_zero)).all()
    assert (samples == toward_zero).any(dim=0).all() and (samples == away_from_zero).any(dim=0).all()

    ulp = (away_from_zero.double() - toward_zero.double()).abs()
    bias_in_ulp = (samples.double().mean(dim=0) - values.double()).abs() / ulp
    # A Bernoulli mean over `draws` samples has standard error <= 0.5 / sqrt(draws) ULP.
    assert bias_in_ulp.max().item() < 5 * 0.5 / math.sqrt(draws)
    record_metric("rounding max |bias| (BF16 ULP)", bias_in_ulp.max().item())
    record_metric("rounding 5-sigma bound (BF16 ULP)", 5 * 0.5 / math.sqrt(draws))

    # Round-to-nearest, by contrast, is biased by a fixed fraction of an ULP.
    nearest_bias = (values.to(torch.bfloat16).double() - values.double()).abs() / ulp
    assert nearest_bias.max().item() > 0.2

    # --- exact values, signed zeros and non-finite values pass through ---
    exact = torch.tensor([1.0, -2.5, 0.0078125, 384.0]).to(torch.bfloat16).float()
    assert torch.equal(stochastic_round_bf16(exact.expand(100, -1), generator=gen).float(), exact.expand(100, -1))
    zeros = stochastic_round_bf16(torch.tensor([0.0, -0.0]).expand(100, -1), generator=gen).float()
    assert (zeros == 0).all()
    assert not torch.signbit(zeros[:, 0]).any() and torch.signbit(zeros[:, 1]).all()
    special = torch.tensor([float("inf"), float("-inf"), float("nan")])
    out = stochastic_round_bf16(special.expand(100, -1).contiguous(), generator=gen).float()
    assert (out[:, 0] == float("inf")).all() and (out[:, 1] == float("-inf")).all()
    assert torch.isnan(out[:, 2]).all()

    # --- no overflow to inf at the top of the finite range ---
    fmax = torch.finfo(torch.float32).max
    extreme = torch.tensor([fmax, -fmax]).expand(1000, -1).contiguous()
    out = stochastic_round_bf16(extreme, generator=gen).float()
    assert torch.isfinite(out).all()
    assert (out[:, 0] == torch.finfo(torch.bfloat16).max).all()
    assert (out[:, 1] == -torch.finfo(torch.bfloat16).max).all()

    # --- deterministic under a seeded generator ---
    x = torch.randn(1000, generator=torch.Generator().manual_seed(0))
    first = stochastic_round_bf16(x, generator=torch.Generator().manual_seed(7))
    again = stochastic_round_bf16(x, generator=torch.Generator().manual_seed(7))
    other = stochastic_round_bf16(x, generator=torch.Generator().manual_seed(8))
    assert torch.equal(first, again) and not torch.equal(first, other)
    with pytest.raises(TypeError):
        stochastic_round_bf16(x.to(torch.bfloat16))

    # --- small steps on a BF16 weight near 1.0 ---
    lr, steps, size = 1e-5, 200, 16_384
    ulp_below_one = 2.0**-8
    assert lr < 0.01 * ulp_below_one

    # Deterministic round-to-nearest write-back: every update is lost.
    stuck = torch.ones(size, dtype=torch.bfloat16)
    for _ in range(steps):
        stuck = (stuck.float() - lr).to(torch.bfloat16)
    assert (stuck.float() - 1.0).abs().max().item() == 0.0

    # AdamWBF16: a constant gradient gives an Adam update of -lr per step.
    weight = nn.Parameter(torch.ones(size, dtype=torch.bfloat16))
    optimizer = AdamWBF16([weight], lr=lr, weight_decay=0.0, seed=1)
    for _ in range(steps):
        weight.grad = torch.ones_like(weight)
        optimizer.step()
    change = weight.detach().float() - 1.0
    assert weight.dtype == torch.bfloat16
    assert (change != 0).any() and (change <= 0).all()
    expected_drift = -steps * lr
    p_move = lr / ulp_below_one
    standard_error = ulp_below_one * math.sqrt(steps * p_move * (1 - p_move) / size)
    assert abs(change.mean().item() - expected_drift) < 5 * standard_error
    assert optimizer.state[weight]["exp_avg"].dtype == torch.float32
    assert optimizer.state[weight]["exp_avg_sq"].dtype == torch.float32
    record_metric("small-step drift: round-to-nearest", (stuck.float() - 1.0).mean().item())
    record_metric("small-step drift: AdamWBF16", change.mean().item())
    record_metric("small-step drift: expected (-steps * lr)", expected_drift)


def test_adamw_bf16_defaults_schedule_and_float32_equivalence():
    opt = PILOT["optimization_ranges"]
    assert optim_module.DEFAULT_LR in opt["learning_rate"] and optim_module.DEFAULT_LR == 1e-5
    assert list(optim_module.DEFAULT_BETAS) == opt["adam_betas"]
    assert optim_module.DEFAULT_EPS == opt["adam_eps"]
    assert optim_module.DEFAULT_WEIGHT_DECAY in opt["weight_decay"]
    assert optim_module.DEFAULT_WARMUP_RATIO == opt["warmup_ratio"]
    assert optim_module.LR_SCHEDULE == opt["lr_schedule"]
    assert opt["optimizer"] == AdamWBF16.__name__

    param = nn.Parameter(torch.zeros(3))
    defaults = AdamWBF16([param]).defaults
    assert defaults == {"lr": 1e-5, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.01}
    with pytest.raises(ValueError):
        AdamWBF16([param], seed=1, generator=torch.Generator())
    with pytest.raises(TypeError):
        bad = nn.Parameter(torch.zeros(3, dtype=torch.float64))
        bad.grad = torch.ones_like(bad)
        AdamWBF16([bad]).step()

    # On float32 parameters the update is standard AdamW.
    torch.manual_seed(0)
    start = torch.randn(64)
    target = torch.randn(64)
    ours = nn.Parameter(start.clone())
    reference = nn.Parameter(start.clone())
    kwargs = dict(lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    opt_ours = AdamWBF16([ours], **kwargs)
    opt_ref = torch.optim.AdamW([reference], **kwargs)
    for _ in range(25):
        for p, optimizer in ((ours, opt_ours), (reference, opt_ref)):
            optimizer.zero_grad()
            ((p - target) ** 2).sum().backward()
            optimizer.step()
    assert not torch.allclose(ours, start, atol=1e-2)
    assert torch.allclose(ours, reference, rtol=1e-6, atol=1e-7)

    # Schedule: linear warmup, cosine decay, serializable state.
    optimizer = AdamWBF16([param], lr=1.0)
    scheduler = build_cosine_warmup_scheduler(optimizer, total_steps=10, warmup_steps=2, min_lr_ratio=0.1)
    factors = []
    for _ in range(12):
        factors.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert factors[0] == 0.5 and factors[1] == 1.0 and factors[2] == 1.0
    assert factors[6] == pytest.approx(0.1 + 0.9 * 0.5)  # halfway through the decay
    assert factors[10] == pytest.approx(0.1) and factors[11] == pytest.approx(0.1)
    assert all(a >= b for a, b in zip(factors[2:], factors[3:]))
    state = scheduler.state_dict()
    assert state["lr_lambdas"][0] == {"total_steps": 10, "warmup_steps": 2, "min_lr_ratio": 0.1}
    default = build_cosine_warmup_scheduler(AdamWBF16([param]), total_steps=2000)
    assert default.lr_lambdas[0].warmup_steps == 100  # warmup_ratio 0.05


# ---------------------------------------------------------------------------
# Gate test 9
# ---------------------------------------------------------------------------


def test_update_and_deterministic_checkpoint_resume(tmp_path, record_metric):
    teacher = ToyGemma(quantized=False, seed=0)
    path = tmp_path / "step2.ckpt"

    # --- continuous reference run: 5 steps, checkpoint after step 2 ---
    torch.manual_seed(123)
    model = ToyGemma(seed=0)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    optimizer = _make_optimizer(model, seed=42)
    scheduler = _make_scheduler(optimizer)
    assert len(optimizer.state) == 0

    masters_0 = model.masters()
    snaps_0 = snapshot_trainer_layers(model)
    losses = [_train_step(model, teacher, optimizer, scheduler)]

    # Step 1 moves the master weights and the dynamic grid.
    masters_1 = model.masters()
    snaps_1 = snapshot_trainer_layers(model)
    moved = [name for name in masters_0 if not torch.equal(masters_0[name], masters_1[name])]
    assert len(moved) == len(masters_0) == 14
    telemetry = [compute_dynamic_grid_telemetry(snaps_0[name], snaps_1[name]) for name in snaps_0]
    mean = {key: sum(t[key] for t in telemetry) / len(telemetry) for key in telemetry[0]}
    assert mean["code_flip_rate"] > 0.0
    assert mean["scale_change_rate"] > 0.0
    assert mean["rel_dequant_frobenius_change"] > 0.0
    assert all(math.isfinite(t["rel_dequant_frobenius_change"]) for t in telemetry)
    for key, value in mean.items():
        record_metric(f"gate9 step-1 mean {key}", value)

    losses.append(_train_step(model, teacher, optimizer, scheduler))
    metadata = save_training_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=2,
        version_id=2,
        arm_name="2a_shared_qad_warmstart",
        bits=BITS,
        group_size=GROUP_SIZE,
        extra_metadata={"seed": 123},
    )
    masters_at_save = model.masters()
    for _ in range(3):
        losses.append(_train_step(model, teacher, optimizer, scheduler))
    assert all(math.isfinite(loss) for loss in losses)
    rng_after_continuous = torch.get_rng_state()

    # --- resumed run: new model, new optimizer, new scheduler ---
    torch.manual_seed(999)
    resumed = ToyGemma(seed=77)
    resumed_optimizer = _make_optimizer(resumed, seed=5)
    resumed_scheduler = _make_scheduler(resumed_optimizer)
    assert not torch.equal(resumed.masters()["layers.0.q_proj.weight"], masters_at_save["layers.0.q_proj.weight"])

    loaded = load_training_checkpoint(
        path, model=resumed, optimizer=resumed_optimizer, scheduler=resumed_scheduler
    )
    assert loaded == metadata
    assert loaded["step"] == 2 and loaded["version_id"] == 2 and loaded["seed"] == 123
    assert loaded["arm_name"] == "2a_shared_qad_warmstart"
    assert (loaded["bits"], loaded["group_size"]) == (BITS, GROUP_SIZE)
    for name, value in resumed.masters().items():
        assert torch.equal(value, masters_at_save[name]) and value.dtype == torch.bfloat16
    # Moments come back in float32, not truncated to the parameter dtype.
    for step, exp_avg, exp_avg_sq in _moments(resumed_optimizer):
        assert step == 2 and exp_avg.dtype == torch.float32 and exp_avg_sq.dtype == torch.float32

    resumed_losses = [_train_step(resumed, teacher, resumed_optimizer, resumed_scheduler) for _ in range(3)]

    # --- bit-exact parity at step 5 ---
    final, final_resumed = model.masters(), resumed.masters()
    max_weight_diff = 0.0
    for name in final:
        assert torch.equal(final[name], final_resumed[name])
        max_weight_diff = max(max_weight_diff, (final[name].float() - final_resumed[name].float()).abs().max().item())
    _assert_snapshots_equal(snapshot_trainer_layers(model), snapshot_trainer_layers(resumed))
    for (step_a, avg_a, sq_a), (step_b, avg_b, sq_b) in zip(_moments(optimizer), _moments(resumed_optimizer)):
        assert step_a == step_b == 5
        assert torch.equal(avg_a, avg_b) and torch.equal(sq_a, sq_b)
    assert scheduler.last_epoch == resumed_scheduler.last_epoch == 5
    assert scheduler.get_last_lr() == resumed_scheduler.get_last_lr()
    assert optimizer.param_groups[0]["lr"] == resumed_optimizer.param_groups[0]["lr"]
    assert optimizer.param_groups[0]["lr"] < TOY_LR  # past warmup, on the cosine
    assert resumed_losses == losses[2:]
    assert torch.equal(
        optimizer.rounding_generator.get_state(), resumed_optimizer.rounding_generator.get_state()
    )
    assert torch.equal(torch.get_rng_state(), rng_after_continuous)
    record_metric("gate9 step-5 resume max |master weight diff|", max_weight_diff)
    record_metric("gate9 step-5 loss (continuous)", losses[4])
    record_metric("gate9 step-5 loss (resumed)", resumed_losses[2])

    # Each restored piece matters: dropping any one of them breaks parity.
    def rerun(**skip):
        torch.manual_seed(999)
        other = ToyGemma(seed=77)
        other_optimizer = _make_optimizer(other, seed=5)
        other_scheduler = _make_scheduler(other_optimizer)
        load_training_checkpoint(
            path,
            model=other,
            optimizer=None if skip.get("optimizer") else other_optimizer,
            scheduler=None if skip.get("scheduler") else other_scheduler,
            restore_rng=not skip.get("rng"),
        )
        for _ in range(3):
            _train_step(other, teacher, other_optimizer, other_scheduler)
        return other.masters()

    for skip in ({"optimizer": True}, {"rng": True}):
        broken = rerun(**skip)
        assert any(not torch.equal(broken[name], final[name]) for name in final)

    # A checkpoint tagged with a different grid is refused.
    wrong_grid = ToyGemma(seed=0)
    for module in wrong_grid.modules():
        if isinstance(module, STEQuantizedLinear):
            module.bits = 4
    with pytest.raises(ValueError, match="W4"):
        load_training_checkpoint(path, model=wrong_grid)
    with pytest.raises(ValueError, match="W3"):
        save_training_checkpoint(
            tmp_path / "bad.ckpt", model=model, optimizer=optimizer, step=5, version_id=5,
            arm_name="x", bits=BITS, group_size=128,
        )


def test_warm_start_fork_preserves_masters_and_resets_optimizer(tmp_path):
    teacher = ToyGemma(quantized=False, seed=0)
    torch.manual_seed(11)
    warm = ToyGemma(seed=0)
    warm_optimizer = _make_optimizer(warm)
    warm_scheduler = _make_scheduler(warm_optimizer)
    for _ in range(4):
        _train_step(warm, teacher, warm_optimizer, warm_scheduler)
    assert len(warm_optimizer.state) == 14 and warm_scheduler.last_epoch == 4

    path = tmp_path / "2a.ckpt"
    save_training_checkpoint(
        path, model=warm, optimizer=warm_optimizer, scheduler=warm_scheduler,
        step=4, version_id=4, arm_name="2a_shared_qad_warmstart", bits=BITS, group_size=GROUP_SIZE,
    )

    arm = ToyGemma(seed=31)
    optimizer, scheduler, fork = fork_from_warm_start(
        path,
        model=arm,
        optimizer_factory=lambda m: _make_optimizer(m, seed=PILOT["optimization_ranges"]["primary_seed"]),
        scheduler_factory=_make_scheduler,
        arm_name="2d_eopd",
    )

    # Exact master shadow weights and W3 state carried over.
    for name, value in arm.masters().items():
        assert torch.equal(value, warm.masters()[name])
    _assert_snapshots_equal(snapshot_trainer_layers(arm), snapshot_trainer_layers(warm))

    # Optimizer and LR schedule start clean.
    assert isinstance(optimizer, AdamWBF16) and len(optimizer.state) == 0
    assert scheduler.last_epoch == 0
    assert optimizer.param_groups[0]["lr"] == TOY_LR * 1 / WARMUP_STEPS
    assert optimizer.param_groups[0]["lr"] != warm_optimizer.param_groups[0]["lr"]
    assert fork == {
        "arm_name": "2d_eopd",
        "step": 0,
        "version_id": 4,
        "bits": BITS,
        "group_size": GROUP_SIZE,
        "parent_arm_name": "2a_shared_qad_warmstart",
        "parent_step": 4,
        "parent_version_id": 4,
        "optimizer_reset": True,
        "lr_schedule_reset": True,
    }

    # The arm trains from there; its first step counts as step 1.
    _train_step(arm, teacher, optimizer, scheduler)
    assert all(step == 1 for step, _, _ in _moments(optimizer))
    assert any(not torch.equal(v, warm.masters()[name]) for name, v in arm.masters().items())

    # Without a scheduler factory only the optimizer is returned.
    optimizer_only, no_scheduler, fork_only = fork_from_warm_start(
        path, model=ToyGemma(seed=32), optimizer_factory=_make_optimizer, arm_name="2c_vanilla_opd"
    )
    assert no_scheduler is None and len(optimizer_only.state) == 0 and not fork_only["lr_schedule_reset"]

    # A factory that hands back a used optimizer is rejected.
    with pytest.raises(ValueError, match="fresh"):
        fork_from_warm_start(
            path, model=ToyGemma(seed=33), optimizer_factory=lambda m: warm_optimizer, arm_name="2b_continued_qad"
        )

    # Snapped checkpoints never stand in for master weights.
    snapped_path = tmp_path / "2a_snapped.ckpt"
    payload = export_snapped_checkpoint(warm, snapped_path)
    assert payload["format"] == "snapped_w3_grid_bf16"
    victim = ToyGemma(seed=34)
    before = victim.masters()
    with pytest.raises(ValueError, match="master_shadow_bf16"):
        load_training_checkpoint(snapped_path, model=victim)
    with pytest.raises(ValueError, match="master_shadow_bf16"):
        fork_from_warm_start(
            snapped_path, model=victim, optimizer_factory=_make_optimizer, arm_name="2d_eopd"
        )
    assert all(torch.equal(before[name], value) for name, value in victim.masters().items())


# ---------------------------------------------------------------------------
# Gate test 8
# ---------------------------------------------------------------------------

EXACT = MismatchTolerance(abs_tol=0.0, rel_tol=0.0)
CALIBRATED = MismatchTolerance(abs_tol=1e-4, rel_tol=0.5)


def _make_engine(trainer, version_id=0):
    engine_model = build_snapped_model(trainer)
    return StatefulPrefixCacheEngine(
        engine_model,
        hidden_fn=engine_model.hidden_states,
        logits_fn=engine_model.project,
        version_id=version_id,
    )


def test_four_path_policy_consistency_and_kv_cache_invalidation(tmp_path, record_metric):
    teacher = ToyGemma(quantized=False, seed=0)
    torch.manual_seed(2026)
    trainer = ToyGemma(seed=0)
    optimizer = _make_optimizer(trainer)
    engine = _make_engine(trainer, version_id=0)
    assert isinstance(engine, RolloutEngineProtocol)
    assert all(isinstance(m, SnappedLinear) for name, m in engine.model.named_modules() if name.endswith("_proj"))

    probe = torch.randint(2, VOCAB, (3, 12), generator=torch.Generator().manual_seed(9))

    def trainer_score(ids):
        with torch.no_grad():
            return trainer.native_forward(ids)

    def audit(trainer_version, cache_invalidation, tolerance=EXACT, **kwargs):
        return run_four_path_policy_audit(
            trainer,
            engine,
            trainer_version=trainer_version,
            probe_ids=probe,
            trainer_score_fn=trainer_score,
            tolerance=tolerance,
            cache_invalidation=cache_invalidation,
            min_topk_overlap=1.0,
            **kwargs,
        )

    # --- synchronous cycle: probe (v0) -> loss -> step -> snap -> sync (v1) + reset -> audit ---
    logits_v0 = engine.score_logits(probe)  # fills the prefix cache at v0
    assert engine.cache_size == 3 and engine.forward_calls == 1
    engine.score_logits(probe)
    assert engine.forward_calls == 1 and engine.cache_hits == 3  # served from the cache
    assert torch.equal(logits_v0, trainer_score(probe))

    _train_step(trainer, teacher, optimizer)

    def sync_v1():
        # Disk reload path: export the snapped checkpoint, reload it, hand it to the engine.
        export_snapped_checkpoint(trainer, tmp_path / "policy_v1.ckpt")
        engine.sync_snapped_weights(load_snapped_checkpoint(tmp_path / "policy_v1.ckpt"), version_id=1)

    path3 = verify_kv_cache_invalidation(
        trainer_score, engine, sync_v1, probe, tolerance=EXACT, min_topk_overlap=1.0
    )
    report = audit(trainer_version=1, cache_invalidation=path3)
    json.dumps(report)

    assert report["passed"] and report["failed_paths"] == []
    assert report["execution_mode"] == "synchronous_first"
    p1 = report["path1_shadow_to_quantized_reference"]
    assert p1["passed"] and p1["num_layers"] == 14 and p1["num_live_bf16_checks"] == 14
    p2 = report["path2_trainer_to_engine"]
    assert p2["passed"] and engine.version_id == 1 and p2["version_match"] and p2["codes_scales_exact"]
    assert p2["metrics"]["sampled_token_logprob_mae"] == 0.0
    assert p2["metrics"]["yu_wang_mismatch_dn"] == 0.0
    assert p2["metrics"]["full_vocab_kl_nats"] == 0.0
    assert p2["metrics"]["topk_overlap"] == 1.0
    assert p2["metrics"]["num_tokens"] == 3 * 11
    p3 = report["path3_kv_cache_invalidation"]
    assert p3["passed"] and p3["run"] and p3["policy_changed"]
    assert (p3["version_before"], p3["version_after"]) == (0, 1)
    assert p3["change_metrics"]["sampled_token_logprob_mae"] > 0.0  # moved away from v0
    assert p3["stale_metrics"]["sampled_token_logprob_mae"] == 0.0  # and onto v1 exactly
    assert p3["stale_metrics"]["full_vocab_kl_nats"] == 0.0
    assert p3["stale_metrics"]["max_abs_logprob_diff"] == 0.0
    p4 = report["path4_staleness"]
    assert p4["passed"] and p4["staleness"] == 0
    _assert_snapshots_equal(engine.snapped_layers(), snapshot_trainer_layers(trainer))
    record_metric("gate8 clean sync: path-2 log-prob MAE", p2["metrics"]["sampled_token_logprob_mae"])
    record_metric("gate8 clean sync: path-2 full-vocab KL", p2["metrics"]["full_vocab_kl_nats"])
    record_metric("gate8 clean sync: path-3 v0->v1 log-prob change", p3["change_metrics"]["sampled_token_logprob_mae"])

    # Path 3 is mandatory: without it the audit does not pass.
    missing = audit(trainer_version=1, cache_invalidation=None)
    assert not missing["passed"] and missing["failed_paths"] == ["path3_kv_cache_invalidation"]

    # --- negative control 1: stale KV / prefix cache ---
    engine.score_logits(probe)  # cache holds v1 state
    _train_step(trainer, teacher, optimizer)

    def sync_v2_without_reset():
        engine.sync_snapped_weights(snapshot_trainer_layers(trainer), version_id=2, reset_cache=False)

    stale = verify_kv_cache_invalidation(
        trainer_score, engine, sync_v2_without_reset, probe, tolerance=CALIBRATED, min_topk_overlap=1.0
    )
    assert not stale["passed"] and not stale["policy_changed"]
    assert stale["change_metrics"]["max_abs_logprob_diff"] == 0.0  # still serving v1 from the cache
    assert stale["stale_metrics"]["sampled_token_logprob_mae"] > 10 * CALIBRATED.threshold()
    assert stale["stale_metrics"]["full_vocab_kl_nats"] > CALIBRATED.threshold()
    assert len(stale["failures"]) >= 3
    record_metric("gate8 stale cache: log-prob MAE before reset", stale["stale_metrics"]["sampled_token_logprob_mae"])
    record_metric("gate8 stale cache: full-vocab KL before reset", stale["stale_metrics"]["full_vocab_kl_nats"])

    # Weights and version are correct, so only path 3 fails: the paths separate
    # cache leakage from numerical mismatch and staleness.
    report = audit(trainer_version=2, cache_invalidation=stale)
    assert not report["passed"] and report["failed_paths"] == ["path3_kv_cache_invalidation"]
    assert report["path2_trainer_to_engine"]["metrics"]["sampled_token_logprob_mae"] == 0.0

    # Resetting the cache clears the stale state.
    fixed = verify_kv_cache_invalidation(
        trainer_score, engine, engine.reset_prefix_cache, probe, tolerance=EXACT, min_topk_overlap=1.0
    )
    assert fixed["passed"] and fixed["policy_changed"]
    assert fixed["stale_metrics"]["sampled_token_logprob_mae"] == 0.0
    assert fixed["stale_metrics"]["full_vocab_kl_nats"] == 0.0
    assert fixed["stale_metrics"]["max_abs_logprob_diff"] == 0.0
    assert audit(trainer_version=2, cache_invalidation=fixed)["passed"]
    record_metric("gate8 stale cache: log-prob MAE after reset", fixed["stale_metrics"]["sampled_token_logprob_mae"])
    record_metric("gate8 stale cache: full-vocab KL after reset", fixed["stale_metrics"]["full_vocab_kl_nats"])

    # --- negative control 2: stale version ---
    report = audit(trainer_version=3, cache_invalidation=fixed, expected_version_id=2)
    assert not report["passed"] and report["failed_paths"] == ["path4_staleness"]
    assert report["path4_staleness"]["staleness"] == 1
    assert not audit_staleness(engine, trainer_version=1)["passed"]  # engine ahead of trainer
    assert audit_staleness(engine, trainer_version=2)["passed"]

    # --- negative control 3: tampered codes / scales, version mismatch ---
    def path2(**kwargs):
        return audit_trainer_to_engine(
            trainer, engine, probe_ids=probe, trainer_score_fn=trainer_score,
            tolerance=EXACT, min_topk_overlap=1.0, **{"expected_version_id": 2, **kwargs},
        )

    assert path2()["passed"]
    layer = engine.model.get_submodule("layers.1.up_proj")
    original_code = layer.codes[0, 0].item()
    layer.codes[0, 0] = original_code - 1 if original_code > 0 else original_code + 1
    tampered = path2()
    assert not tampered["passed"] and not tampered["codes_scales_exact"]
    assert tampered["mismatched_layers"] == ["layers.1.up_proj"]
    layer.codes[0, 0] = original_code
    assert path2()["passed"]

    original_scale = layer.scales[0, 0].clone()
    layer.scales[0, 0] = original_scale * 2
    tampered = path2()
    assert not tampered["passed"] and tampered["mismatched_layers"] == ["layers.1.up_proj"]
    layer.scales[0, 0] = original_scale
    assert path2()["passed"]

    # A corrupted weight with intact codes and scales is caught by the probe instead.
    original_weight = layer.snapped_weight.clone()
    layer.snapped_weight.mul_(1.5)
    corrupted = path2()
    assert not corrupted["passed"] and corrupted["codes_scales_exact"]
    assert corrupted["metrics"]["full_vocab_kl_nats"] > 0.0
    layer.snapped_weight.copy_(original_weight)
    assert path2()["passed"]

    mismatch = path2(expected_version_id=7)
    assert not mismatch["passed"] and not mismatch["version_match"]
    with pytest.raises(ValueError):
        engine.sync_snapped_weights({"layers.0.q_proj": snap_weight(torch.zeros(64, 64), BITS, GROUP_SIZE)}, 3)

    # --- negative control 4: abs_tol + rel_tol * d_ref vs. a bare 2 * D_initial ---
    assert CALIBRATED.within(1e-5, d_ref=0.0) and not CALIBRATED.within(5e-2, d_ref=0.0)
    assert not (1e-5 <= 2 * 0.0)  # the naive rule rejects harmless noise when D_initial = 0
    assert 0.3 <= 2 * 0.2 and not CALIBRATED.within(0.3, d_ref=0.2)  # and accepts real drift when it is large
    assert CALIBRATED.threshold(0.2) == pytest.approx(1e-4 + 0.1)

    logits = trainer_score(probe)[:, :-1].float()
    reference = torch.log_softmax(logits, dim=-1)
    targets = probe[:, 1:]
    noise = torch.randn(logits.shape, generator=torch.Generator().manual_seed(4))
    harmless = compute_policy_mismatch_metrics(reference, torch.log_softmax(logits + 1e-5 * noise, dim=-1), targets)
    genuine = compute_policy_mismatch_metrics(reference, torch.log_softmax(logits + 5e-2 * noise, dim=-1), targets)
    assert 0.0 < harmless["sampled_token_logprob_mae"] < 1e-4
    assert check_mismatch_within_tolerance(harmless, CALIBRATED, d_ref=0.0, min_topk_overlap=0.9) == []
    assert check_mismatch_within_tolerance(harmless, EXACT, d_ref=0.0) != []
    assert genuine["sampled_token_logprob_mae"] > 1e-2
    assert check_mismatch_within_tolerance(genuine, CALIBRATED, d_ref=0.0, min_topk_overlap=0.9) != []
    record_metric("gate8 tolerance: harmless noise log-prob MAE", harmless["sampled_token_logprob_mae"])
    record_metric("gate8 tolerance: genuine mismatch log-prob MAE", genuine["sampled_token_logprob_mae"])

    # Metric definitions on a hand-built case.
    a = torch.log(torch.tensor([[0.5, 0.25, 0.125, 0.125]]))
    b = torch.log(torch.tensor([[0.25, 0.5, 0.125, 0.125]]))
    m = compute_policy_mismatch_metrics(a, b, torch.tensor([0]), top_k=1)
    assert m["delta_logprob_mean"] == pytest.approx(math.log(2)) == m["yu_wang_mismatch_dn"]
    assert m["abs_logprob_diff_mean"] == pytest.approx(math.log(2)) == m["sampled_token_logprob_mae"]
    assert m["full_vocab_kl_nats"] == pytest.approx(0.25 * math.log(2))
    assert m["topk_overlap"] == 0.0
    assert compute_policy_mismatch_metrics(a, b, torch.tensor([0]), top_k=2)["topk_overlap"] == 1.0
    signed = compute_policy_mismatch_metrics(
        torch.cat([a, b]), torch.cat([b, a]), torch.tensor([0, 0]), mask=torch.tensor([1, 1])
    )
    assert signed["yu_wang_mismatch_dn"] == pytest.approx(0.0, abs=1e-12)  # cancels in the signed mean
    assert signed["abs_logprob_diff_mean"] == pytest.approx(math.log(2))  # but not in the absolute mean


# ---------------------------------------------------------------------------
# Checksums, request drain, sampling and stop-token parity
# ---------------------------------------------------------------------------


def test_weight_grid_checksum_detects_any_code_or_scale_change(tmp_path):
    trainer = ToyGemma(seed=0)
    engine = _make_engine(trainer, version_id=0)
    probe = torch.randint(2, VOCAB, (2, 10), generator=torch.Generator().manual_seed(3))

    def path2():
        return audit_trainer_to_engine(
            trainer, engine, expected_version_id=0, probe_ids=probe,
            trainer_score_fn=lambda ids: trainer.native_forward(ids).detach(),
            tolerance=EXACT, min_topk_overlap=1.0,
        )

    clean = path2()
    json.dumps(clean)
    assert clean["passed"] and clean["grid_checksum_match"] and clean["codes_scales_exact"]
    assert clean["trainer_grid_checksum"] == clean["engine_grid_checksum"]
    assert len(clean["trainer_grid_checksum"]) == 64 and int(clean["trainer_grid_checksum"], 16) >= 0

    # Deterministic, independent of mapping order, and equal for the three
    # forms a snapped policy takes: fresh snapshots, engine buffers, a reloaded file.
    layers = snapshot_trainer_layers(trainer)
    reference = compute_weight_grid_checksum(layers)
    assert reference == clean["trainer_grid_checksum"] == compute_weight_grid_checksum(layers)
    assert compute_weight_grid_checksum(dict(reversed(list(layers.items())))) == reference
    assert compute_weight_grid_checksum(engine.snapped_layers()) == reference
    export_snapped_checkpoint(trainer, tmp_path / "policy.ckpt")
    reloaded = load_snapped_checkpoint(tmp_path / "policy.ckpt")
    assert all(isinstance(layer, SnappedLinear) for layer in reloaded.values())
    assert compute_weight_grid_checksum(reloaded) == reference

    # One code off by one grid step.
    name = "layers.1.up_proj"
    layer = engine.model.get_submodule(name)
    original_code = layer.codes[3, 5].item()
    layer.codes[3, 5] = original_code - 1 if original_code > 0 else original_code + 1
    tampered = path2()
    assert not tampered["passed"] and not tampered["grid_checksum_match"]
    assert tampered["engine_grid_checksum"] != tampered["trainer_grid_checksum"] == reference
    assert tampered["mismatched_layers"] == [name]
    assert any("checksum" in failure for failure in tampered["failures"])
    layer.codes[3, 5] = original_code
    assert path2()["grid_checksum_match"]

    # One scale moved by one BF16 step.
    original_scale = layer.scales[0, 0].clone()
    layer.scales[0, 0] = torch.nextafter(original_scale.float(), torch.tensor(float("inf"))).to(torch.bfloat16) * 1.01
    assert layer.scales[0, 0] != original_scale
    assert not path2()["grid_checksum_match"]
    layer.scales[0, 0] = original_scale
    assert path2()["passed"]

    # Names, the layer set and the grid are part of the checksum.
    renamed = {("x." + key if key == name else key): value for key, value in layers.items()}
    assert compute_weight_grid_checksum(renamed) != reference
    assert compute_weight_grid_checksum({k: v for k, v in layers.items() if k != name}) != reference
    assert compute_weight_grid_checksum({}) != reference
    other_grid = dict(layers)
    snap = layers[name]
    other_grid[name] = type(snap)(snap.codes, snap.scales, snap.snapped_weight, 4, snap.group_size)
    assert compute_weight_grid_checksum(other_grid) != reference
    bad_dtype = dict(layers)
    bad_dtype[name] = type(snap)(snap.codes.to(torch.int16), snap.scales, snap.snapped_weight, 3, snap.group_size)
    with pytest.raises(ValueError):
        compute_weight_grid_checksum(bad_dtype)

    # A training step changes it.
    teacher = ToyGemma(quantized=False, seed=0)
    torch.manual_seed(5)
    _train_step(trainer, teacher, _make_optimizer(trainer))
    assert compute_weight_grid_checksum(snapshot_trainer_layers(trainer)) != reference
    assert not path2()["grid_checksum_match"]


def test_frozen_teacher_checksum_match_and_tamper():
    teacher = ToyGemma(quantized=False, seed=0)
    teacher.requires_grad_(False)
    expected = compute_parameter_checksum(teacher)
    assert len(expected) == 64 and expected == compute_parameter_checksum(teacher)
    assert expected == compute_parameter_checksum(copy.deepcopy(teacher))
    assert expected == compute_parameter_checksum(ToyGemma(quantized=False, seed=0))
    assert expected != compute_parameter_checksum(ToyGemma(quantized=False, seed=1))

    report = verify_frozen_teacher_checksum(teacher, expected)
    json.dumps(report)
    assert report["passed"] and report["checksum_match"] and report["checksum"] == expected
    assert report["trainable_parameters"] == [] and report["parameters_with_grad"] == []

    # The tied LM head is one parameter and is hashed once.
    assert "lm_head.weight" not in dict(teacher.named_parameters())
    assert teacher.lm_head.weight is teacher.embed_tokens.weight

    # A single weight moved by one BF16 step.
    weight = teacher.layers[1].down_proj.weight
    original = weight[2, 7].clone()
    with torch.no_grad():
        weight[2, 7] = torch.nextafter(original.float(), torch.tensor(float("inf"))).to(torch.bfloat16) * 1.01
    assert weight[2, 7] != original
    drifted = verify_frozen_teacher_checksum(teacher, expected)
    assert not drifted["passed"] and not drifted["checksum_match"]
    assert "checksum" in drifted["failures"][0]
    with torch.no_grad():
        weight[2, 7] = original
    assert verify_frozen_teacher_checksum(teacher, expected)["passed"]

    # A sign flip of zero changes the bytes and is caught as well.
    with torch.no_grad():
        saved = teacher.final_norm.weight[0].clone()
        teacher.final_norm.weight[0] = 0.0
        zero = compute_parameter_checksum(teacher)
        teacher.final_norm.weight[0] = -0.0
        assert compute_parameter_checksum(teacher) != zero
        teacher.final_norm.weight[0] = saved
    assert compute_parameter_checksum(teacher) == expected

    # Dtype is part of the checksum.
    assert compute_parameter_checksum(copy.deepcopy(teacher).float()) != expected

    # A teacher that can train, or has received a gradient, is not frozen.
    weight.requires_grad_(True)
    unfrozen = verify_frozen_teacher_checksum(teacher, expected)
    assert not unfrozen["passed"] and unfrozen["checksum_match"]
    assert unfrozen["trainable_parameters"] == ["layers.1.down_proj.weight"]
    weight.sum().backward()
    assert verify_frozen_teacher_checksum(teacher, expected)["parameters_with_grad"] == ["layers.1.down_proj.weight"]
    weight.requires_grad_(False)
    stale_grad = verify_frozen_teacher_checksum(teacher, expected)
    assert not stale_grad["passed"] and stale_grad["trainable_parameters"] == []
    weight.grad = None
    assert verify_frozen_teacher_checksum(teacher, expected)["passed"]


def test_synchronous_mode_requires_drained_requests():
    teacher = ToyGemma(quantized=False, seed=0)
    torch.manual_seed(8)
    trainer = ToyGemma(seed=0)
    engine = _make_engine(trainer, version_id=0)
    probe = torch.randint(2, VOCAB, (2, 10), generator=torch.Generator().manual_seed(3))

    drained = audit_staleness(engine, trainer_version=0)
    assert drained["passed"] and drained["in_flight_requests"] == 0 and drained["requests_drained"]
    assert drained["execution_mode"] == "synchronous_first"
    assert drained["execution_mode"] == PILOT["hardware_profiling_required"]["execution_mode"]

    busy = audit_staleness(engine, trainer_version=0, in_flight_requests=2)
    assert not busy["passed"] and busy["staleness"] == 0 and not busy["requests_drained"]
    assert busy["failures"] == ["2 request(s) in flight across the version swap"]
    both = audit_staleness(engine, trainer_version=1, in_flight_requests=1)
    assert not both["passed"] and len(both["failures"]) == 2

    # Outside synchronous mode the count is reported but does not fail the path.
    bounded = audit_staleness(engine, trainer_version=1, max_staleness=1, in_flight_requests=2)
    assert bounded["passed"] and bounded["execution_mode"] == "bounded_staleness"
    assert bounded["in_flight_requests"] == 2 and not bounded["requests_drained"]
    with pytest.raises(ValueError):
        audit_staleness(engine, trainer_version=0, in_flight_requests=-1)

    # In the full audit an undrained swap fails path 4 and nothing else.
    def trainer_score(ids):
        with torch.no_grad():
            return trainer.native_forward(ids)

    engine.score_logits(probe)
    _train_step(trainer, teacher, _make_optimizer(trainer))
    path3 = verify_kv_cache_invalidation(
        trainer_score,
        engine,
        lambda: engine.sync_snapped_weights(snapshot_trainer_layers(trainer), version_id=1),
        probe,
        tolerance=EXACT,
        min_topk_overlap=1.0,
    )
    common = dict(
        trainer_version=1, probe_ids=probe, trainer_score_fn=trainer_score, tolerance=EXACT,
        cache_invalidation=path3, min_topk_overlap=1.0,
    )
    clean = run_four_path_policy_audit(trainer, engine, **common)
    assert clean["passed"] and clean["path4_staleness"]["requests_drained"]
    assert clean["path2_trainer_to_engine"]["grid_checksum_match"]
    undrained = run_four_path_policy_audit(trainer, engine, in_flight_requests=3, **common)
    assert not undrained["passed"] and undrained["failed_paths"] == ["path4_staleness"]
    assert undrained["path4_staleness"]["in_flight_requests"] == 3


def test_sampling_and_stop_token_parity():
    training = PROTOCOL["sampling"]["training_opd"]
    stop_ids = [1, 106, 50]

    same = verify_sampling_and_stop_parity(training, dict(training), stop_ids, [50, 1, 106])
    json.dumps(same)
    assert same["passed"] and same["both_untruncated"] and same["sampling_match"] and same["stop_ids_match"]
    assert same["trainer_stop_ids"] == same["engine_stop_ids"] == [1, 50, 106] and same["failures"] == []
    assert verify_sampling_and_stop_parity(TrainingSamplingConfig(), training, stop_ids, stop_ids)["passed"]
    assert verify_sampling_and_stop_parity({}, TrainingSamplingConfig(), [1], [1])["passed"]

    # An engine left on the evaluation defaults truncates the behavior policy.
    evaluation = {k: v for k, v in PROTOCOL["sampling"]["evaluation"].items() if k != "thinking_enabled"}
    truncated = verify_sampling_and_stop_parity(training, {**training, **evaluation}, stop_ids, stop_ids)
    assert not truncated["passed"] and not truncated["both_untruncated"] and not truncated["sampling_match"]
    assert truncated["stop_ids_match"]
    assert "engine sampling" in truncated["failures"][0] and "top_p" in truncated["failures"][0]
    for field, value in (("temperature", 0.7), ("top_k", 64), ("repetition_penalty", 1.1),
                         ("min_p", 0.05), ("logit_bias", {5: -1.0}), ("min_tokens", 4)):
        for side in (0, 1):
            configs = [dict(training), dict(training)]
            configs[side][field] = value
            report = verify_sampling_and_stop_parity(*configs, stop_ids, stop_ids)
            assert not report["passed"] and not report["both_untruncated"], field
    # Truncated identically on both sides is still not allowed.
    both = verify_sampling_and_stop_parity({"top_k": 64}, {"top_k": 64}, stop_ids, stop_ids)
    assert not both["passed"] and len(both["failures"]) == 2
    unknown = verify_sampling_and_stop_parity(training, {**training, "beam_width": 4}, stop_ids, stop_ids)
    assert not unknown["passed"]

    # Stop lists: the model config lists two ids, the generation config three.
    mismatch = verify_sampling_and_stop_parity(training, training, [1, 106], [1, 106, 50])
    assert not mismatch["passed"] and mismatch["sampling_match"] and not mismatch["stop_ids_match"]
    assert mismatch["failures"] == ["stop-token ids differ: trainer only [], engine only [50]"]
    reverse = verify_sampling_and_stop_parity(training, training, [1, 106, 50], [1])
    assert "trainer only [50, 106]" in reverse["failures"][0]
    duplicated = verify_sampling_and_stop_parity(training, training, [1, 1, 106], [1, 106])
    assert not duplicated["passed"] and "duplicates" in duplicated["failures"][0]
    assert duplicated["trainer_stop_ids"] == duplicated["engine_stop_ids"]
    empty = verify_sampling_and_stop_parity(training, training, [], [])
    assert not empty["passed"] and not empty["stop_ids_match"] and len(empty["failures"]) == 2

    # The same list defines the loss mask.
    ids = torch.tensor([[2, 9, 9, 7, 50, 7, 106, 0]])
    two = build_completion_mask(ids, torch.tensor([3]), [1, 106], PAD)
    three = build_completion_mask(ids, torch.tensor([3]), stop_ids, PAD)
    assert two.sum().item() == 4 and three.sum().item() == 2


# ---------------------------------------------------------------------------
# Full RNG resume
# ---------------------------------------------------------------------------


def _draws():
    """One draw from every global generator."""
    return (
        random.random(),
        random.gauss(0.0, 1.0),
        float(np.random.rand()),
        float(np.random.standard_normal()),
        int(np.random.randint(0, 2**31 - 1)),
        torch.rand(3).tolist(),
    )


def test_checkpoint_restores_python_numpy_torch_and_optimizer_rng(tmp_path):
    teacher = ToyGemma(quantized=False, seed=0)
    path = tmp_path / "rng.ckpt"

    def seed_everything(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def continue_run(model, optimizer, scheduler):
        """Three updates, each preceded by draws from every global generator."""
        history = []
        for _ in range(3):
            history.append(_draws())
            history.append(_train_step(model, teacher, optimizer, scheduler))
        return history

    # --- reference run: 2 steps, checkpoint, then the continuation ---
    seed_everything(123)
    model = ToyGemma(seed=0)
    optimizer = _make_optimizer(model, seed=42)
    scheduler = _make_scheduler(optimizer)
    for _ in range(2):
        _draws()
        _train_step(model, teacher, optimizer, scheduler)
    random.gauss(0.0, 1.0)  # leaves a cached second Gaussian in the Python generator
    np.random.standard_normal()  # and in the NumPy legacy generator
    assert random.getstate()[2] is not None and np.random.get_state()[3] == 1

    saved = capture_rng_state()
    save_training_checkpoint(
        path, model=model, optimizer=optimizer, scheduler=scheduler, step=2, version_id=2,
        arm_name="2d_published_eopd", bits=BITS, group_size=GROUP_SIZE,
    )
    reference = continue_run(model, optimizer, scheduler)
    reference_masters = model.masters()
    reference_generator = optimizer.rounding_generator.get_state()

    # --- the file holds plain containers and loads without pickle ---
    payload = torch.load(path, map_location="cpu", weights_only=True)
    rng = payload["rng_state"]
    assert set(rng) == {"torch_cpu", "torch_cuda", "python_random", "numpy_random"}
    assert set(rng["python_random"]) == {"version", "state", "gauss_next"}
    assert rng["python_random"]["version"] == 3 and len(rng["python_random"]["state"]) == 625
    assert all(type(value) is int for value in rng["python_random"]["state"])
    assert type(rng["python_random"]["gauss_next"]) is float
    assert rng["numpy_random"]["bit_generator"] == "MT19937" and len(rng["numpy_random"]["key"]) == 624
    assert all(type(value) is int for value in rng["numpy_random"]["key"])
    assert rng["numpy_random"]["has_gauss"] == 1 and type(rng["numpy_random"]["cached_gaussian"]) is float
    assert rng["python_random"] == saved["python_random"] and rng["numpy_random"] == saved["numpy_random"]
    assert list(payload["optimizer_state"]["rounding_generator_states"]) == ["cpu"]

    # --- resumed run: everything scrambled first ---
    def resume(restore_rng=True, optimizer_seed=7, **load_kwargs):
        seed_everything(999)
        _draws()
        resumed = ToyGemma(seed=77)
        resumed_optimizer = _make_optimizer(resumed, seed=optimizer_seed)
        resumed_scheduler = _make_scheduler(resumed_optimizer)
        load_training_checkpoint(
            path, model=resumed, optimizer=resumed_optimizer, scheduler=resumed_scheduler,
            restore_rng=restore_rng, **load_kwargs,
        )
        return continue_run(resumed, resumed_optimizer, resumed_scheduler), resumed, resumed_optimizer

    history, resumed, resumed_optimizer = resume()
    assert history == reference  # every Python, NumPy and torch draw, and every loss
    for name, value in resumed.masters().items():
        assert torch.equal(value, reference_masters[name])
    assert torch.equal(resumed_optimizer.rounding_generator.get_state(), reference_generator)
    # All four generator families end in the same state as the reference run.
    seed_everything(123)
    again, _, _ = resume()
    assert again == reference

    # Without the RNG restore, the draws and the training batches both differ.
    broken, broken_model, _ = resume(restore_rng=False)
    assert broken[0] != reference[0] and broken != reference
    assert any(not torch.equal(v, reference_masters[k]) for k, v in broken_model.masters().items())

    # Each generator family is restored on its own.
    seed_everything(1)
    restore_rng_state({"torch_cpu": saved["torch_cpu"]})  # older checkpoints carry torch state only
    partial = _draws()
    restore_rng_state(saved)
    full = _draws()
    assert partial[5] == full[5] and partial[:5] != full[:5]
    restore_rng_state(saved)
    assert _draws() == full
    assert full == reference[0]

    # A state that went through JSON is still accepted.
    round_tripped = json.loads(json.dumps({k: saved[k] for k in ("python_random", "numpy_random")}))
    restore_rng_state({"torch_cpu": saved["torch_cpu"], **round_tripped})
    assert _draws() == full
