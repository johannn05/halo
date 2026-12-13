"""Per-step telemetry of an offline GRPO run, recorded beside Halo's trainer without changing it: the optimizer step's
rows by advantage sign, their signed, token-weighted and probability-weighted advantage mass, the share of
negative-row tokens under the ``min_log_prob`` floor, and the gradient norm before and after clipping.

The advantage sums are raw; the token- and probability-weighted columns weigh each row ``1/group_size`` as Halo's
loss numerator does, the probability-weighted one summing the row's ``pg_objective`` (``exp(log p) * A`` per token).
Rows with a zero advantage are counted apart (Halo's ``positive/*`` metrics include them). ``grpo_net_pg`` is the
step's policy-gradient objective before the KL term under ``loss_type: grpo`` normalization, ``dapo_net_pg`` the same
rows under ``dapo``. One CSV row per logged step, appended across the legs of a run: a resumed leg can repeat steps,
so readers keep the last row of each step (:func:`read_steps`), and the clip rate is computed from the whole file.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

HALO_LOG_KEYS = (
    "loss", "learning_rate", "min_log_prob_restriction",
    "positive/kl_mean", "negative/kl_mean", "positive/logps_mean", "negative/logps_mean",
    "positive/ref_logps_mean", "negative/ref_logps_mean", "positive/pg_objective_mean", "negative/pg_objective_mean",
    "negative/logps_unclamped_mean", "num_unmasked_output_tokens_seen",
)  # fmt: skip
STEP_KEYS = (
    "n_rows", "n_pos_rows", "n_neg_rows", "n_zero_rows", "n_unique_groups", "tokens",
    "sum_pos_adv", "sum_neg_adv", "net_adv_sum",
    "token_weighted_pos_adv", "token_weighted_neg_adv", "net_token_weighted_adv",
    "prob_weighted_pos_contrib", "prob_weighted_neg_contrib", "net_prob_weighted_contrib",
    "grpo_net_pg", "dapo_net_pg", "neg_tokens", "neg_clamped_tokens", "neg_clamped_frac",
)  # fmt: skip
CLIP_KEYS = ("grad_norm_pre_clip", "grad_norm_post_clip_expected", "grad_norm_post_clip_measured", "was_clipped")
CSV_COLUMNS = ("step", *CLIP_KEYS, *STEP_KEYS, *HALO_LOG_KEYS)


def row_records(
    sample_values: Mapping[str, Any], advantages: Any, mask: Any, group_sizes: Any, group_ids: Optional[Any],
    min_log_prob: Optional[float],
) -> list[dict[str, Any]]:
    """One record per row of a micro-batch, from the tensors Halo passes ``_record_sign_metrics``."""
    import torch  # noqa: PLC0415

    weight = mask.to(torch.float32)
    unclamped = sample_values["logps_unclamped"].detach().float()
    pg = sample_values["pg_objective"].detach().float()
    below = (unclamped < min_log_prob) if min_log_prob is not None else torch.zeros_like(unclamped, dtype=torch.bool)
    columns = {
        "advantage": advantages.detach().float(),
        "tokens": weight.sum(dim=1),
        "pg_sum": (pg * weight).sum(dim=1),
        "tokens_below_floor": (below.float() * weight).sum(dim=1),
        "group_size": group_sizes.detach().float(),
    }
    values = {key: tensor.cpu().tolist() for key, tensor in columns.items()}
    ids = group_ids.detach().cpu().tolist() if group_ids is not None else [None] * len(values["advantage"])
    return [{**{key: values[key][index] for key in values}, "group_id": ids[index]} for index in range(len(ids))]


def step_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The step's telemetry from its rows' records (``row_records``)."""
    positive = [row for row in rows if row["advantage"] > 0]
    negative = [row for row in rows if row["advantage"] < 0]
    weight = {id(row): 1.0 / row["group_size"] for row in rows}

    def total(selected: Sequence[Mapping[str, Any]], value: Any) -> float:
        return float(sum(weight[id(row)] * value(row) for row in selected))

    pos_adv, neg_adv = sum(row["advantage"] for row in positive), sum(row["advantage"] for row in negative)
    pos_tok = total(positive, lambda row: row["advantage"] * row["tokens"])
    neg_tok = total(negative, lambda row: row["advantage"] * row["tokens"])
    pos_pg, neg_pg = total(positive, lambda row: row["pg_sum"]), total(negative, lambda row: row["pg_sum"])
    row_weights = total(rows, lambda row: 1.0)
    token_weights = total(rows, lambda row: row["tokens"])
    grpo = total(rows, lambda row: row["pg_sum"] / max(row["tokens"], 1.0)) / row_weights if row_weights else math.nan
    dapo = total(rows, lambda row: row["pg_sum"]) / token_weights if token_weights else math.nan
    neg_tokens = sum(row["tokens"] for row in negative)
    neg_below = sum(row["tokens_below_floor"] for row in negative)
    ids = [row["group_id"] for row in rows]
    return {
        "n_rows": len(rows),
        "n_pos_rows": len(positive),
        "n_neg_rows": len(negative),
        "n_zero_rows": len(rows) - len(positive) - len(negative),
        "n_unique_groups": len(set(ids)) if None not in ids else "",
        "tokens": sum(row["tokens"] for row in rows),
        "sum_pos_adv": pos_adv,
        "sum_neg_adv": neg_adv,
        "net_adv_sum": pos_adv + neg_adv,
        "token_weighted_pos_adv": pos_tok,
        "token_weighted_neg_adv": neg_tok,
        "net_token_weighted_adv": pos_tok + neg_tok,
        "prob_weighted_pos_contrib": pos_pg,
        "prob_weighted_neg_contrib": neg_pg,
        "net_prob_weighted_contrib": pos_pg + neg_pg,
        "grpo_net_pg": grpo,
        "dapo_net_pg": dapo,
        "neg_tokens": neg_tokens,
        "neg_clamped_tokens": neg_below,
        "neg_clamped_frac": neg_below / neg_tokens if neg_tokens else "",
    }


def clip_summary(pre_clip: float, post_measured: Optional[float], max_grad_norm: float) -> dict[str, Any]:
    """The clip columns of a step. HF logs the norm before clipping, which scales it to at most
    ``max_grad_norm``."""
    clipped = max_grad_norm > 0 and pre_clip > max_grad_norm
    return {
        "grad_norm_pre_clip": pre_clip,
        "grad_norm_post_clip_expected": min(pre_clip, max_grad_norm) if max_grad_norm > 0 else pre_clip,
        "grad_norm_post_clip_measured": "" if post_measured is None else post_measured,
        "was_clipped": int(clipped),
    }


def read_steps(path: Path) -> list[dict[str, Any]]:
    """The CSV's rows by step, the last row of a repeated step kept, numbers as floats, in step order."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = {int(row["step"]): row for row in csv.DictReader(handle)}

    def number(value: str) -> Any:
        try:
            return float(value)
        except ValueError:
            return value

    return [{key: number(value) for key, value in rows[step].items()} for step in sorted(rows)]


def gradient_norm(parameters: Any) -> float:
    """L2 norm of the gradients present on ``parameters`` (a DTensor contributes its local shard)."""
    import torch  # noqa: PLC0415

    squares = []
    for parameter in parameters:
        grad = parameter.grad
        if grad is None:
            continue
        local = grad.to_local() if hasattr(grad, "to_local") else grad
        squares.append(local.detach().float().pow(2).sum())
    return float(torch.stack(squares).sum().sqrt()) if squares else 0.0


class TelemetryRecorder:
    """Wraps a trainer's ``compute_loss`` (to read each micro-batch's group ids and sizes) and
    ``_record_sign_metrics`` (to read its per-token values), and writes one CSV row per logged training step."""

    def __init__(self, path: Path, max_grad_norm: float):
        self.path = Path(path)
        self.max_grad_norm = float(max_grad_norm)
        self.rows: list[dict[str, Any]] = []
        self.batch: dict[str, Any] = {}
        self.post_clip: Optional[float] = None
        self.pending: dict[str, Any] = {}

    def install(self, trainer: Any) -> None:
        compute_loss, record = trainer.compute_loss, trainer._record_sign_metrics

        def computed(model: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
            self.batch = {"group_size": inputs.get("group_size"), "group_id": inputs.get("group_id")}
            return compute_loss(model, inputs, *args, **kwargs)

        def recorded(sample_values: Any, advantages: Any, mask: Any, rows: Any = None) -> Any:
            if trainer.model.training and rows is None and self.batch.get("group_size") is not None:
                self.rows += row_records(
                    sample_values, advantages, mask, self.batch["group_size"], self.batch.get("group_id"),
                    trainer._live_min_log_prob,
                )  # fmt: skip
            return record(sample_values, advantages, mask, rows)

        trainer.compute_loss = computed
        trainer._record_sign_metrics = recorded
        trainer.add_callback(self.callback())

    def callback(self) -> Any:
        from transformers import TrainerCallback  # noqa: PLC0415

        recorder = self

        class Telemetry(TrainerCallback):
            def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, model: Any = None, **kw: Any) -> None:
                recorder.post_clip = gradient_norm(model.parameters()) if model is not None else None

            def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
                recorder.pending = {"step": state.global_step, **step_summary(recorder.rows)}
                recorder.rows = []

            def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kw: Any) -> None:
                if not logs or "loss" not in logs or recorder.pending.get("step") != state.global_step:
                    return
                recorder.write(recorder.pending, logs)
                recorder.pending = {}

        return Telemetry()

    def write(self, step: Mapping[str, Any], logs: Mapping[str, Any]) -> dict[str, Any]:
        clip = clip_summary(float(logs.get("grad_norm", math.nan)), self.post_clip, self.max_grad_norm)
        row = {**dict(step), **clip, **{key: logs.get(key, "") for key in HALO_LOG_KEYS}}
        new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            if new:
                writer.writeheader()
            writer.writerow({key: row.get(key, "") for key in CSV_COLUMNS})
        return row


def min_log_prob_schedule(trainer: Any) -> dict[str, Any]:
    """The ``min_log_prob`` ramp the trainer runs: the scheduler callback's ends and the model's current floor."""
    schedulers = [
        callback for callback in trainer.callback_handler.callbacks
        if getattr(callback, "attribute_name", None) == "min_log_prob"
    ]  # fmt: skip
    if len(schedulers) > 1:
        raise RuntimeError(f"{len(schedulers)} min_log_prob schedulers on one trainer")
    scheduler = schedulers[0] if schedulers else None
    return {
        "scheduled": scheduler is not None,
        "initial": getattr(scheduler, "initial_value", None),
        "final": getattr(scheduler, "final_value", None),
        "model_floor_at_start": getattr(trainer.model, "min_log_prob", None),
        "config_floor": getattr(trainer, "min_log_prob", None),
    }
