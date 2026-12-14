"""Isolated native Halo QAD launcher, header-masking collator, GPU smoke, Step-125 gate, and export for #21B2.

    python scripts/edgethink/train_qad_21b2.py train configs/edgethink/recipes/qad_w3_affine_21b2.yaml --dry-run-config
    python scripts/edgethink/train_qad_21b2.py gpu-smoke --recipe configs/edgethink/recipes/qad_w3_affine_21b2.yaml --out <json>
    python scripts/edgethink/train_qad_21b2.py gate-step --checkpoint <dir> --recipe <yaml> --prompts <jsonl> --out <json>
    python scripts/edgethink/train_qad_21b2.py pin-and-export --checkpoint <dir> --pinned <dir> --export-dir <dir> --recipe <yaml> --out <json>

Runs Halo's unmodified ``scripts/training/distillation/teacher_distill.py`` via ``run_patched_script``, replacing
``load_policy_model`` (wraps 258 decoder linears with ``AffineSTEQuantizedLinear`` bound by SHA-256 to calibrated
``5c_nosmooth`` buffers) and ``_text_distill_collator`` (masks structural ``<|turn>model\\n`` header starts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import launcher_common as common  # noqa: E402
from quantization.affine_ste import (  # noqa: E402
    AFFINE_BITS,
    AFFINE_GRID_NAME,
    AFFINE_GROUP_SIZE,
    AFFINE_LEVELS,
    AFFINE_PHYSICAL_BPW,
    AFFINE_QUANTIZER_KIND,
    AFFINE_SCALES_SUFFIX,
    AFFINE_ZP_SUFFIX,
    AffineSnappedLinear,
    AffineSTEQuantizedLinear,
    affine_dequantize,
    build_affine_module_manifest,
    build_affine_quantizer_binding,
    snap_affine_weight,
    verify_affine_on_grid,
    verify_affine_params,
    verify_affine_sidecar_binding,
    verify_checkpoint_buffers_unchanged,
    wrap_decoder_linears_affine,
    wrapped_affine_snap_sha256,
)
from quantization.fixed_clip import bf16_bytes_sha256, stored_snap_sha256  # noqa: E402
from quantization.mixed_precision import TRAINING_STATE_SUFFIXES, WEIGHT_SUFFIX, file_sha256, named_digest_sha256  # noqa: E402

TEACHER_DISTILL_SCRIPT = "scripts/training/distillation/teacher_distill.py"
GEMMA4_MODEL_HEADER_TEXT = "<|turn>model\n"
GEMMA4_MODEL_HEADER_IDS: tuple[int, int, int] = (105, 4368, 107)
LABEL_IGNORE_INDEX = -100
EXPECTED_WRAPPED_LINEARS = 258
VRAM_LIMIT_BYTES = 125 * 10**9
STOCK_MODEL_ID = "google/gemma-4-E4B-it"
STOCK_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
REQUIRED_HALO_QAD = {
    "use_chunked_distillation_loss": True,
    "distill_loss": "kl_divergence",
    "distill_topk": 64,
    "distill_alpha": 1.0,
    "save_only_model": False,
    "attn_implementation": "sdpa",
    "bf16_optimizer": True,
    "gradient_checkpointing": True,
    "assistant_message_template": GEMMA4_MODEL_HEADER_TEXT,
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# QAD-specific structural assistant-header masking (ZERO halo/ edits)
# ---------------------------------------------------------------------------


def mask_structural_assistant_headers(
    input_ids: Tensor,
    labels: Tensor,
    header_ids: Sequence[int] = GEMMA4_MODEL_HEADER_IDS,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> tuple[Tensor, dict[str, int]]:
    """Mask every structural assistant-span start ``<|turn>model\\n`` in ``labels`` to ``ignore_index``.

    For each row ``i`` and position ``s``, masks ``labels[i, s : s + len(header_ids)] = ignore_index`` iff:
    ``labels[i, s] != ignore_index`` AND ``(s == 0 or labels[i, s - 1] == ignore_index)`` AND
    ``input_ids[i, s : s + len(header_ids)].tolist() == list(header_ids)``.

    A mid-completion occurrence of ``header_ids`` inside an already-supervised span has ``labels[i, s - 1] != -100``
    and stays unmasked. Under causal shift ``hard_labels = labels[..., 1:]``, masking ``labels[i, s : s + 3]``
    excludes predicting all three header tokens while keeping ``labels[i, s + 3]`` (first completion token,
    predicted from ``\\n`` at ``s + 2``) fully supervised.
    """
    if input_ids.shape != labels.shape or input_ids.ndim != 2:
        raise ValueError(
            f"input_ids {tuple(input_ids.shape)} and labels {tuple(labels.shape)} must be matching 2D tensors"
        )
    target = [int(t) for t in header_ids]
    hlen = len(target)
    if hlen == 0:
        raise ValueError("header_ids must be non-empty")

    out_labels = labels.clone()
    spans_checked = 0
    headers_masked = 0
    tokens_masked = 0
    ids_cpu = input_ids.detach().to("cpu").tolist()
    lbl_cpu = out_labels.detach().to("cpu").tolist()

    for row_idx, (row_ids, row_lbl) in enumerate(zip(ids_cpu, lbl_cpu)):
        seq_len = len(row_ids)
        pos = 0
        while pos < seq_len:
            if row_lbl[pos] != ignore_index and (pos == 0 or row_lbl[pos - 1] == ignore_index):
                spans_checked += 1
                if pos + hlen <= seq_len and row_ids[pos : pos + hlen] == target:
                    out_labels[row_idx, pos : pos + hlen] = ignore_index
                    headers_masked += 1
                    tokens_masked += hlen
                    pos += hlen
                    continue
            pos += 1

    return out_labels, {
        "spans_checked": spans_checked,
        "headers_masked": headers_masked,
        "tokens_masked": tokens_masked,
    }


class HeaderMaskingCollator:
    """Separable wrapper around Halo's completion-only collator that masks structural ``<|turn>model\\n`` headers."""

    def __init__(
        self,
        base_collator: Any,
        header_ids: Sequence[int] = GEMMA4_MODEL_HEADER_IDS,
        ignore_index: int = LABEL_IGNORE_INDEX,
    ) -> None:
        self.base_collator = base_collator
        self.header_ids = tuple(int(t) for t in header_ids)
        self.ignore_index = int(ignore_index)
        self.stats: dict[str, int] = {
            "batches": 0,
            "spans_checked": 0,
            "headers_masked": 0,
            "tokens_masked": 0,
        }

    def _apply(self, batch: Any) -> Any:
        if isinstance(batch, Mapping) and "input_ids" in batch and "labels" in batch:
            masked, counts = mask_structural_assistant_headers(
                batch["input_ids"], batch["labels"], self.header_ids, self.ignore_index
            )
            updated = dict(batch)
            updated["labels"] = masked
            self.stats["batches"] += 1
            for key, val in counts.items():
                self.stats[key] += val
            return updated
        return batch

    def torch_call(self, examples: Any) -> Any:
        if hasattr(self.base_collator, "torch_call"):
            batch = self.base_collator.torch_call(examples)
        else:
            batch = self.base_collator(examples)
        return self._apply(batch)

    def __call__(self, features: Any, return_tensors: Optional[str] = None) -> Any:
        if return_tensors is not None:
            batch = self.base_collator(features, return_tensors=return_tensors)
        else:
            batch = self.base_collator(features)
        return self._apply(batch)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base_collator, name)


def header_masking_distill_collator(
    original: Callable[..., Any],
    state: dict[str, Any],
    header_ids: Sequence[int] = GEMMA4_MODEL_HEADER_IDS,
) -> Callable[..., Any]:
    """Patch factory for ``teacher_distill._text_distill_collator`` adding structural header masking."""

    def factory(args: Any, tokenizer: Any, model_config: Any, generation_config: Any) -> Any:
        if getattr(args, "train_on_completions_only", True):
            encoded = list(tokenizer.encode(GEMMA4_MODEL_HEADER_TEXT, add_special_tokens=False))
            if encoded != list(header_ids):
                raise ValueError(
                    f"tokenizer encodes {GEMMA4_MODEL_HEADER_TEXT!r} as {encoded}, expected {list(header_ids)}"
                )
        base_collator = original(args, tokenizer, model_config, generation_config)
        wrapped = HeaderMaskingCollator(base_collator, header_ids=header_ids)
        state["header_masking_collator"] = wrapped
        return wrapped

    return factory


# ---------------------------------------------------------------------------
# Recipe validation & SHA-bound affine policy loader
# ---------------------------------------------------------------------------


def validate_affine_qad_recipe(halo: Mapping[str, Any], edge: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a #21B2 asymmetric W3 QAD recipe and return its execution plan."""
    problems: list[str] = []
    if edge.get("stage") != "qad_affine_21b2":
        problems.append(f"edgethink.stage is {edge.get('stage')!r}, expected 'qad_affine_21b2'")
    if edge.get("mode", "halo_trainer") != "halo_trainer":
        problems.append(f"edgethink.mode is {edge.get('mode')!r}, expected 'halo_trainer'")

    quant = dict(edge.get("quantizer") or {})
    if quant.get("grid") != AFFINE_GRID_NAME:
        problems.append(f"edgethink.quantizer.grid is {quant.get('grid')!r}, expected {AFFINE_GRID_NAME!r}")
    if quant.get("bits") != AFFINE_BITS:
        problems.append(f"edgethink.quantizer.bits is {quant.get('bits')!r}, expected {AFFINE_BITS}")
    if quant.get("group_size") != AFFINE_GROUP_SIZE:
        problems.append(f"edgethink.quantizer.group_size is {quant.get('group_size')!r}, expected {AFFINE_GROUP_SIZE}")
    if quant.get("expected_wrapped_linears") != EXPECTED_WRAPPED_LINEARS:
        problems.append(
            f"edgethink.quantizer.expected_wrapped_linears is {quant.get('expected_wrapped_linears')!r}, "
            f"expected {EXPECTED_WRAPPED_LINEARS}"
        )
    prefixes = quant.get("allowed_target_prefixes")
    if prefixes != ["model.language_model"]:
        problems.append(f"edgethink.quantizer.allowed_target_prefixes is {prefixes!r}, expected ['model.language_model']")

    for key in ("affine_params_file", "start_checkpoint"):
        if not isinstance(edge.get(key), str) or not edge[key]:
            problems.append(f"edgethink.{key} must be a non-empty path string")
    for key in ("affine_params_sha256", "start_snap_sha256"):
        val = edge.get(key)
        if not isinstance(val, str) or not SHA256_RE.fullmatch(val):
            problems.append(f"edgethink.{key} must be a 64-char lowercase hex SHA-256, got {val!r}")

    for key in ("model_name_or_path", "teacher_model", "output_dir"):
        if not halo.get(key):
            problems.append(f"{key} is not set")
    if halo.get("model_name_or_path") != edge.get("start_checkpoint"):
        problems.append(
            f"model_name_or_path {halo.get('model_name_or_path')!r} != edgethink.start_checkpoint "
            f"{edge.get('start_checkpoint')!r}"
        )
    if halo.get("use_peft"):
        problems.append("use_peft must be false for affine W3 master-weight QAD")
    if halo.get("lowp_precision") not in (None, "bf16"):
        problems.append("lowp_precision must be unset or 'bf16'")
    if halo.get("save_strategy") == "no":
        problems.append("save_strategy must not be 'no': checkpoints must be resumable")
    if halo.get("train_on_completions_only") is False:
        problems.append("train_on_completions_only must be true")
    problems += common.check_values(halo, REQUIRED_HALO_QAD)

    if problems:
        raise common.RecipeError(problems)

    return {
        "stage": "qad_affine_21b2",
        "mode": "halo_trainer",
        "init_tag": str(edge.get("init_tag", "b1_600_clean")),
        "student": str(halo["model_name_or_path"]),
        "teacher": str(halo["teacher_model"]),
        "teacher_revision": halo.get("teacher_model_revision"),
        "output_dir": str(halo["output_dir"]),
        "halo_script": TEACHER_DISTILL_SCRIPT,
        "quantizer": {
            "quantizer_kind": AFFINE_QUANTIZER_KIND,
            "grid": AFFINE_GRID_NAME,
            "bits": AFFINE_BITS,
            "levels": AFFINE_LEVELS,
            "group_size": AFFINE_GROUP_SIZE,
            "physical_bpw": AFFINE_PHYSICAL_BPW,
            "allowed_target_prefixes": list(prefixes),
            "expected_wrapped_linears": EXPECTED_WRAPPED_LINEARS,
        },
        "affine_params_file": str(edge["affine_params_file"]),
        "affine_params_sha256": str(edge["affine_params_sha256"]),
        "start_checkpoint": str(edge["start_checkpoint"]),
        "start_snap_sha256": str(edge["start_snap_sha256"]),
        "mask_assistant_header": bool(edge.get("mask_assistant_header", True)),
        "runtime_patches": [
            common.PER_TOWER_ATTENTION_PATCH,
            "load_policy_model -> wrap_decoder_linears_affine (5c_nosmooth fixed buffers)",
            "_text_distill_collator -> HeaderMaskingCollator (<|turn>model\\n masked)",
        ],
        "loss": "chunked top-64 forward KL (distill_alpha=1.0, assistant header masked)",
        "resumable": True,
    }


def _affine_layer_gradients(model: Any) -> dict[str, int]:
    """Audit gradients on all wrapped master weights, fixed affine buffers, and non-decoder parameters."""
    layers = [m for m in model.modules() if isinstance(m, AffineSTEQuantizedLinear)]
    grads = [layer.weight.grad for layer in layers]
    present = [g for g in grads if g is not None]
    buffer_grads = 0
    for layer in layers:
        for buf in (layer.affine_scales, layer.affine_zero_points):
            if getattr(buf, "grad", None) is not None and bool(buf.grad.ne(0).any()):
                buffer_grads += 1
    wrapped_weight_ids = {id(layer.weight) for layer in layers}
    non_decoder_grads = sum(
        1
        for param in model.parameters()
        if id(param) not in wrapped_weight_ids and param.grad is not None and bool(param.grad.ne(0).any())
    )
    return {
        "wrapped": len(layers),
        "with_gradient": len(present),
        "finite": sum(bool(torch.isfinite(g).all()) for g in present),
        "nonzero": sum(bool(g.ne(0).any()) for g in present),
        "affine_buffer_nonzero_grads": buffer_grads,
        "non_decoder_nonzero_grads": non_decoder_grads,
    }


def _affine_module_facts(module: Any) -> Optional[dict[str, Any]]:
    if module is None or not hasattr(module, "parameters"):
        return None
    params = list(module.parameters())
    return {
        "class": type(module).__name__,
        "wrapped_affine_linears": sum(isinstance(child, AffineSTEQuantizedLinear) for child in module.modules()),
        "parameters": sum(p.numel() for p in params),
        "trainable_parameters": sum(p.numel() for p in params if p.requires_grad),
        "dtypes": sorted({str(p.dtype) for p in params}),
        "training_mode": bool(getattr(module, "training", False)),
    }


def affine_policy_loader(
    original: Callable[..., Any],
    plan: Mapping[str, Any],
    state: dict[str, Any],
    output_dir: Path,
    resume_from: Any = None,
) -> Callable[..., Any]:
    """Wrap ``teacher_distill.load_policy_model`` with SHA-bound ``AffineSTEQuantizedLinear`` & sidecar checks."""

    def load(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        if hasattr(result, "model"):
            model, tokenizer = result.model, getattr(result, "tokenizer", None)
        else:
            model, tokenizer = result[0], result[1]

        prefixes = tuple(plan["quantizer"]["allowed_target_prefixes"])
        pre_manifest = build_affine_module_manifest(
            model, group_size=AFFINE_GROUP_SIZE, allowed_target_prefixes=prefixes
        )
        if pre_manifest["summary"]["violations"]:
            raise RuntimeError(f"affine manifest violations: {pre_manifest['summary']['violations']}")
        expected_shapes = {
            m["path"]: (int(m["weight_shape"][0]), int(m["weight_shape"][1]) // AFFINE_GROUP_SIZE)
            for m in pre_manifest["modules"]
            if m["quantized"]
        }
        scales, zps, params_binding = verify_affine_params(
            plan["affine_params_file"],
            plan["affine_params_sha256"],
            expected_shapes,
            group_size=AFFINE_GROUP_SIZE,
        )
        manifest = wrap_decoder_linears_affine(
            model,
            scales,
            zps,
            group_size=AFFINE_GROUP_SIZE,
            allowed_target_prefixes=prefixes,
            freeze_non_targets=True,
        )
        wrapped_n = manifest["wrap"]["num_wrapped_modules"]
        expected_n = int(plan["quantizer"]["expected_wrapped_linears"])
        if wrapped_n != expected_n:
            raise RuntimeError(f"wrapped {wrapped_n} affine linears, expected {expected_n}")

        binding = build_affine_quantizer_binding(
            params_binding=params_binding,
            start_checkpoint=plan["start_checkpoint"],
            start_snap_sha256=plan["start_snap_sha256"],
            wrapped_layers=wrapped_n,
            allowed_target_prefixes=prefixes,
            group_size=AFFINE_GROUP_SIZE,
        )
        state["manifest"] = manifest
        state["model"] = model
        state["tokenizer"] = tokenizer
        state["affine_scales"] = scales
        state["affine_zero_points"] = zps
        state["affine_quantizer_binding"] = binding

        if resume_from:
            resume_path = output_dir / "checkpoint" if resume_from is True else Path(str(resume_from))
            if output_dir.resolve() not in resume_path.resolve().parents and resume_path.resolve() != output_dir.resolve():
                raise ValueError(f"{resume_path} is outside {output_dir}: refusing cross-run resume")
            sidecar = common.find_checkpoint_sidecar(resume_path)
            if sidecar is None:
                raise ValueError(f"no {common.QUANTIZER_SIDECAR} found beside resumed checkpoint {resume_path}")
            recorded = json.loads(sidecar.read_text(encoding="utf-8")).get("quantizer")
            if not isinstance(recorded, dict):
                raise ValueError(f"{sidecar} holds no quantizer block")
            verify_affine_sidecar_binding(recorded, binding, str(sidecar))
            if resume_path.is_dir():
                state["resume_buffer_check"] = verify_checkpoint_buffers_unchanged(resume_path, scales, zps)
            state["start_snap_check"] = "verified via sidecar + stored checkpoint buffers on resume"
        else:
            device = "cuda:0" if torch.cuda.is_available() else None
            live_snap = wrapped_affine_snap_sha256(model, device=device)
            state["step0_snap_sha256"] = live_snap
            if live_snap != plan["start_snap_sha256"]:
                raise ValueError(
                    f"step-0 affine snap digest {live_snap} != expected {plan['start_snap_sha256']}: "
                    "master weights or calibrated buffers do not match Pre-Gate B 5c_nosmooth"
                )
            state["start_snap_check"] = "byte-exact match to start_snap_sha256"

        existing_sidecar = output_dir / common.QUANTIZER_SIDECAR
        if existing_sidecar.is_file():
            existing_q = json.loads(existing_sidecar.read_text(encoding="utf-8")).get("quantizer")
            if not isinstance(existing_q, dict):
                raise ValueError(f"{existing_sidecar} holds no quantizer block")
            verify_affine_sidecar_binding(existing_q, binding, str(existing_sidecar))
        extra = {
            "stage": "qad_affine_21b2",
            "mode": "halo_trainer",
            "init_tag": plan.get("init_tag", "b1_600_clean"),
            "mask_assistant_header": bool(plan.get("mask_assistant_header", True)),
            common.START_SNAP_KEY: plan["start_snap_sha256"],
        }
        state["sidecar"] = str(common.write_quantizer_sidecar(output_dir, binding, extra))
        return result

    return load


def affine_smoke_recorder(path: Path, state: dict[str, Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Record trainer/student/teacher facts, per-step VRAM & timing, affine gradient audit, and collator stats."""

    def factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def run(trainer: Any, *args: Any, **kwargs: Any) -> Any:
            import transformers  # noqa: PLC0415

            record: dict[str, Any] = {"steps": [], "gradients": [], "logs": [], "error": None}

            class Recorder(transformers.TrainerCallback):
                def on_train_begin(self, args, trainer_state, control, **kw):
                    record["train_started"] = time.monotonic()
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()

                def on_step_begin(self, args, trainer_state, control, **kw):
                    record["_step_started"] = time.monotonic()

                def on_pre_optimizer_step(self, args, trainer_state, control, model=None, **kw):
                    if model is not None and len(record["gradients"]) < 8:
                        record["gradients"].append(
                            {"step": trainer_state.global_step + 1, **_affine_layer_gradients(model)}
                        )

                def on_step_end(self, args, trainer_state, control, **kw):
                    now = time.monotonic()
                    cuda = torch.cuda.is_available()
                    record["steps"].append(
                        {
                            "step": trainer_state.global_step,
                            "seconds": round(now - record.get("_step_started", now), 3),
                            "seconds_since_train_begin": round(now - record["train_started"], 3),
                            "peak_allocated": int(torch.cuda.max_memory_allocated()) if cuda else None,
                            "peak_reserved": int(torch.cuda.max_memory_reserved()) if cuda else None,
                        }
                    )

                def on_log(self, args, trainer_state, control, logs=None, **kw):
                    record["logs"].append({"step": trainer_state.global_step, **dict(logs or {})})

            trainer.add_callback(Recorder())
            record["trainer_class"] = type(trainer).__name__
            record["student"] = _affine_module_facts(getattr(trainer, "model", None))
            record["teacher"] = _affine_module_facts(getattr(trainer, "teacher_model", None))
            started = time.monotonic()
            try:
                return original(trainer, *args, **kwargs)
            except BaseException as error:
                record["error"] = f"{type(error).__name__}: {error}"[:2000]
                raise
            finally:
                optimizer = getattr(trainer, "optimizer", None)
                record["optimizer_class"] = (
                    None if optimizer is None else f"{type(optimizer).__module__}.{type(optimizer).__name__}"
                )
                record["run_seconds"] = round(time.monotonic() - started, 3)
                record["global_step"] = int(getattr(getattr(trainer, "state", None), "global_step", -1))
                record["max_steps"] = int(getattr(getattr(trainer, "state", None), "max_steps", -1))
                record["manifest_wrapped"] = (state.get("manifest") or {}).get("wrap", {}).get("num_wrapped_modules")
                record["step0_snap_sha256"] = state.get("step0_snap_sha256")
                record["start_snap_check"] = state.get("start_snap_check")
                record["resume_buffer_check"] = state.get("resume_buffer_check")
                collator = state.get("header_masking_collator")
                record["header_masking_stats"] = dict(collator.stats) if collator is not None else None
                for key in ("stopped_at_step", "stopped_without_checkpoint", "final_checkpoint", "final_step", "aborted"):
                    record[key] = state.get(key)
                if torch.cuda.is_available():
                    record["device"] = torch.cuda.get_device_name(0)
                    record["device_total_memory"] = int(torch.cuda.get_device_properties(0).total_memory)
                record.pop("_step_started", None)
                record.pop("train_started", None)
                state["smoke"] = record
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")

        return run

    return factory


def run_halo_affine_qad(
    halo: Mapping[str, Any],
    plan: Mapping[str, Any],
    overrides: Sequence[str] = (),
    *,
    module: Any = None,
    enable_attn: Optional[Callable[[], Any]] = None,
    smoke_metrics: Optional[Path] = None,
    stop_at_step: Optional[int] = None,
    abort_above_eval_loss: Optional[float] = None,
    abort_at_step: Optional[int] = None,
    abort_eval_loss_jump: Optional[float] = None,
    extra_trainer_wrapper: Optional[Callable[[Callable[..., Any]], Callable[..., Any]]] = None,
) -> dict[str, Any]:
    """Run Halo's unmodified ``teacher_distill.py`` with ``AffineSTEQuantizedLinear`` and header masking."""
    state: dict[str, Any] = {}
    common.enable_per_tower_attention(state, enable_attn)
    config_path = common.write_halo_config(halo)
    if module is None:
        script = common.halo_script(TEACHER_DISTILL_SCRIPT)
        module = common.load_script_module(script, "edgethink_halo_teacher_distill_21b2")

    output_dir = Path(plan["output_dir"])
    patches: dict[str, Callable[[Any], Any]] = {
        "load_policy_model": lambda original: affine_policy_loader(
            original, plan, state, output_dir, halo.get("resume_from_checkpoint")
        )
    }
    if plan.get("mask_assistant_header", True):
        patches["_text_distill_collator"] = lambda original: header_masking_distill_collator(original, state)

    staged = common.staged_runner(
        state,
        stop_at_step=stop_at_step,
        abort_above_eval_loss=abort_above_eval_loss,
        abort_at_step=abort_at_step,
        abort_eval_loss_jump=abort_eval_loss_jump,
    )

    def wrap_runner(original: Callable[..., Any]) -> Callable[..., Any]:
        fn = staged(original)
        if extra_trainer_wrapper is not None:
            fn = extra_trainer_wrapper(fn)
        if smoke_metrics is not None:
            fn = affine_smoke_recorder(Path(smoke_metrics), state)(fn)
        return fn

    patches["run_trainer"] = wrap_runner
    common.run_patched_script(module, [str(config_path), *overrides], patches, script_name=TEACHER_DISTILL_SCRIPT)
    return state


# ---------------------------------------------------------------------------
# Live 2-step GPU smoke (Entry Gate #4): step-0 parity + header mask + resume + Humming round-trip
# ---------------------------------------------------------------------------


def _verify_humming_roundtrip_checkpoint(
    checkpoint_dir: Path,
    scales_by_path: Mapping[str, Tensor],
    zero_points_by_path: Mapping[str, Tensor],
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Pack all 258 trained affine layers via Humming dense 3-bit packing and assert byte-exact dequant parity."""
    import humming_int3_probe_21c1 as h_int3  # noqa: PLC0415

    handles: dict[str, Any] = {}
    for file in sorted(checkpoint_dir.glob(f"*{WEIGHT_SUFFIX}")):
        handle = safe_open(str(file), framework="pt")
        for key in handle.keys():
            handles[key] = handle

    layers_checked = 0
    exact_layers = 0
    max_abs_diff = 0.0
    digests: dict[str, bytes] = {}
    for path in sorted(scales_by_path):
        key = f"{path}.weight"
        w = handles[key].get_tensor(key).to(device)
        sc = scales_by_path[path].to(device)
        zp = zero_points_by_path[path].to(device)
        snap = snap_affine_weight(w, sc, zp, AFFINE_GROUP_SIZE)
        verify_affine_on_grid(snap)
        codes_u8 = snap.codes.to("cpu", dtype=torch.uint8)
        zp_u8 = snap.affine_zero_points.to("cpu", dtype=torch.uint8)
        sc_cpu = snap.affine_scales.to("cpu")
        snapped_cpu = snap.snapped_weight.to("cpu")

        wp = h_int3.pack_dense_int3(codes_u8, packed_dim=1)
        zpp = h_int3.pack_dense_int3(zp_u8, packed_dim=0)
        unpacked_codes = h_int3.unpack_dense_int3(wp, packed_dim=1).to(torch.int8)
        unpacked_zp = h_int3.unpack_dense_int3(zpp, packed_dim=0).to(torch.int8)
        rebuilt = affine_dequantize(unpacked_codes, sc_cpu, unpacked_zp, AFFINE_GROUP_SIZE)
        diff = float((rebuilt.float() - snapped_cpu.float()).abs().max().item())
        exact = bool(torch.equal(rebuilt, snapped_cpu))
        layers_checked += 1
        exact_layers += int(exact)
        max_abs_diff = max(max_abs_diff, diff)
        digests[key] = bf16_bytes_sha256(snapped_cpu)

    return {
        "layers_checked": layers_checked,
        "exact_layers": exact_layers,
        "max_abs_diff": max_abs_diff,
        "snapped_decoder_linear_sha256": named_digest_sha256(digests),
        "passed": layers_checked == len(scales_by_path) and exact_layers == len(scales_by_path) and max_abs_diff == 0.0,
    }


def _live_header_mask_observer(proof_out: dict[str, Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Before step 1 on live ``DistributedTeacherDistillationTrainer``, prove header tokens have 0 loss & 0 grad."""

    def wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
        def run(trainer: Any, *args: Any, **kwargs: Any) -> Any:
            device = next(trainer.model.parameters()).device
            tokenizer = trainer.processing_class
            if hasattr(tokenizer, "tokenizer"):
                tokenizer = tokenizer.tokenizer
            header = list(tokenizer.encode(GEMMA4_MODEL_HEADER_TEXT, add_special_tokens=False))
            loader = trainer.get_train_dataloader()
            raw_batch = next(iter(loader))
            batch = {k: (v.to(device) if isinstance(v, Tensor) else v) for k, v in raw_batch.items()}
            # Pick the first row in the live batch with a masked structural assistant header [105, 4368, 107].
            chosen_row = None
            first_sup = -1
            for row_idx in range(batch["input_ids"].shape[0]):
                sup_pos = (batch["labels"][row_idx] != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).flatten().tolist()
                if sup_pos and sup_pos[0] >= 3 and batch["input_ids"][row_idx, sup_pos[0] - 3 : sup_pos[0]].tolist() == header:
                    chosen_row = row_idx
                    first_sup = sup_pos[0]
                    break
            if chosen_row is None:
                raise RuntimeError("smoke batch has no row with masked header immediately before first supervised token")

            ids_0 = batch["input_ids"][chosen_row : chosen_row + 1].clone()
            lbl_0 = batch["labels"][chosen_row : chosen_row + 1].clone()
            mask_0 = (
                batch["attention_mask"][chosen_row : chosen_row + 1].clone()
                if "attention_mask" in batch
                else torch.ones_like(ids_0)
            )
            hdr_start = first_sup - 3
            hdr_labels_masked = lbl_0[0, hdr_start:first_sup].tolist() == [LABEL_IGNORE_INDEX] * 3

            # Compute live trainer loss (chunked top-64 KL + logged sft_loss) on masked vs unmasked header batch.
            # Halo's StoredMetricsMixin accumulates eval metrics into trainer._stored_metrics["eval"]; flush() reads
            # both distillation_loss and sft_loss and clears the buffer cleanly before real training starts.
            was_training = trainer.model.training
            trainer.model.eval()
            try:
                if hasattr(trainer, "_stored_metrics") and "eval" in trainer._stored_metrics:
                    trainer._stored_metrics["eval"].flush()
                with torch.no_grad():
                    loss_masked = float(
                        trainer.compute_loss(
                            trainer.model, {"input_ids": ids_0, "attention_mask": mask_0, "labels": lbl_0}
                        ).item()
                    )
                    m_masked = trainer._stored_metrics["eval"].flush() if hasattr(trainer, "_stored_metrics") else {}
                    distill_masked = float(m_masked.get("distillation_loss", loss_masked))
                    sft_masked = float(m_masked["sft_loss"]) if "sft_loss" in m_masked else None

                    lbl_unmasked = lbl_0.clone()
                    lbl_unmasked[0, hdr_start:first_sup] = ids_0[0, hdr_start:first_sup]
                    loss_unmasked = float(
                        trainer.compute_loss(
                            trainer.model, {"input_ids": ids_0, "attention_mask": mask_0, "labels": lbl_unmasked}
                        ).item()
                    )
                    m_unmasked = trainer._stored_metrics["eval"].flush() if hasattr(trainer, "_stored_metrics") else {}
                    distill_unmasked = float(m_unmasked.get("distillation_loss", loss_unmasked))
                    sft_unmasked = float(m_unmasked["sft_loss"]) if "sft_loss" in m_unmasked else None
            finally:
                if hasattr(trainer, "_stored_metrics") and "eval" in trainer._stored_metrics:
                    trainer._stored_metrics["eval"].flush()
                if was_training:
                    trainer.model.train()

            # Verify shifting: hard_labels = lbl_0[:, 1:] excludes header positions and includes first completion token.
            hard_labels = lbl_0[:, 1:]
            supervised_shift = hard_labels != LABEL_IGNORE_INDEX
            rows_s, cols_s = supervised_shift.nonzero().unbind(-1)
            projected_positions = set((rows_s * (supervised_shift.size(1) + 1) + cols_s).tolist())
            header_shift_positions = [p for p in (hdr_start - 1, hdr_start, hdr_start + 1) if p >= 0]
            header_in_projected = any(p in projected_positions for p in header_shift_positions)
            first_comp_in_projected = (hdr_start + 2) in projected_positions

            # Also prove a synthetic mid-completion [105, 4368, 107] stays UNMASKED when passed through
            # mask_structural_assistant_headers (labels[k - 1] != -100).
            mid_pos = min(first_sup + 4, ids_0.shape[1] - 4)
            ids_mid = ids_0.clone()
            lbl_mid = lbl_0.clone()
            ids_mid[0, mid_pos : mid_pos + 3] = torch.tensor(header, device=device, dtype=ids_mid.dtype)
            lbl_mid[0, mid_pos - 1 : mid_pos + 4] = ids_mid[0, mid_pos - 1 : mid_pos + 4]
            lbl_mid_after, _ = mask_structural_assistant_headers(ids_mid, lbl_mid, header)
            mid_completion_preserved = (
                lbl_mid_after[0, mid_pos : mid_pos + 3].tolist() == header
                and lbl_mid_after[0, hdr_start:first_sup].tolist() == [LABEL_IGNORE_INDEX] * 3
            )

            proof_out.update(
                {
                    "header_ids": header,
                    "header_start_index": hdr_start,
                    "first_supervised_index": first_sup,
                    "header_labels_all_ignored": hdr_labels_masked,
                    "header_positions_in_projected_loss": header_in_projected,
                    "first_completion_in_projected_loss": first_comp_in_projected,
                    "mid_completion_header_preserved": mid_completion_preserved,
                    "distillation_loss_masked": distill_masked,
                    "distillation_loss_unmasked": distill_unmasked,
                    "sft_loss_masked": sft_masked,
                    "sft_loss_unmasked": sft_unmasked,
                    "distillation_loss_delta_when_unmasked": abs(distill_unmasked - distill_masked),
                    "sft_loss_delta_when_unmasked": None
                    if (sft_masked is None or sft_unmasked is None)
                    else abs(sft_unmasked - sft_masked),
                    "passed": bool(
                        hdr_labels_masked
                        and (not header_in_projected)
                        and first_comp_in_projected
                        and mid_completion_preserved
                        and math.isfinite(distill_masked)
                        and (sft_masked is not None and math.isfinite(sft_masked))
                        and abs(distill_unmasked - distill_masked) > 0.0
                        and abs(sft_unmasked - sft_masked) > 0.0
                    ),
                }
            )
            if not proof_out["passed"]:
                raise RuntimeError(f"live QAD header-mask proof failed: {proof_out}")
            return original(trainer, *args, **kwargs)

        return run

    return wrapper


def run_gpu_smoke(
    recipe_path: Path,
    out_json: Path,
    *,
    sets: Sequence[str] = (),
    scratch_root: Path = Path("/tmp/smoke_21b2"),
) -> dict[str, Any]:
    """Run the mandatory 2-step native QAD GPU smoke (step-0 parity, live header mask, 0->2 vs 0->1->2 resume, Humming)."""
    started = time.monotonic()
    if scratch_root.exists():
        shutil.rmtree(scratch_root, ignore_errors=True)
    scratch_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"stage": "gpu_smoke_21b2", "recipe": str(recipe_path), "passed": False}
    try:
        halo_base, edge = common.load_recipe(recipe_path)
        common.apply_sets(halo_base, sets)
        # Keep smoke fast by taking the first 16 rows from the dataset if it's a save_to_disk dir, else reuse dataset.
        smoke_ds_dir = scratch_root / "smoke_dataset"
        import datasets  # noqa: PLC0415

        ds_path = halo_base["dataset"][0]
        if Path(ds_path).is_dir():
            loaded = datasets.load_from_disk(ds_path)
            small_train = loaded["train"].select(range(min(16, len(loaded["train"]))))
            small_test = loaded["test"].select(range(min(4, len(loaded["test"])))) if "test" in loaded else small_train.select(range(2))
            datasets.DatasetDict({"train": small_train, "test": small_test}).save_to_disk(str(smoke_ds_dir))
            smoke_dataset = [str(smoke_ds_dir)]
        else:
            smoke_dataset = list(halo_base["dataset"])

        common_smoke_overrides = {
            "dataset": smoke_dataset,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 2,
            "per_device_eval_batch_size": 2,
            "max_steps": 2,
            "warmup_steps": 1,
            "eval_strategy": "no",
            "eval_on_start": False,
            "save_strategy": "steps",
            "save_steps": 1,
            "save_total_limit": 3,
            "save_only_model": False,
            "logging_steps": 1,
            "logging_first_step": True,
            "seed": 42,
        }

        # 1) Uninterrupted 0 -> 2 (in-process with live header-mask proof + step-0 parity + gradient/VRAM audit)
        unint_dir = scratch_root / "uninterrupted"
        unint_metrics = scratch_root / "uninterrupted_metrics.json"
        halo_unint = {**halo_base, **common_smoke_overrides, "output_dir": str(unint_dir)}
        plan_unint = validate_affine_qad_recipe(halo_unint, edge)
        header_proof: dict[str, Any] = {}
        state_unint = run_halo_affine_qad(
            halo_unint,
            plan_unint,
            smoke_metrics=unint_metrics,
            extra_trainer_wrapper=_live_header_mask_observer(header_proof),
        )
        unint_rec = json.loads(unint_metrics.read_text(encoding="utf-8"))
        report["step0_snap_sha256"] = state_unint.get("step0_snap_sha256")
        report["expected_start_snap_sha256"] = plan_unint["start_snap_sha256"]
        report["step0_parity_passed"] = state_unint.get("step0_snap_sha256") == plan_unint["start_snap_sha256"]
        report["live_header_mask_proof"] = header_proof
        report["uninterrupted_metrics"] = unint_rec

        # Free GPU before running clean resumed subprocess (1 -> 2 from checkpoint-1)
        scales_ref = state_unint["affine_scales"]
        zps_ref = state_unint["affine_zero_points"]
        ckpt1_buf = verify_checkpoint_buffers_unchanged(unint_dir / "checkpoint-1", scales_ref, zps_ref)
        ckpt2_buf = verify_checkpoint_buffers_unchanged(unint_dir / "checkpoint-2", scales_ref, zps_ref)
        report["checkpoint_buffer_checks"] = {"checkpoint_1": ckpt1_buf, "checkpoint_2": ckpt2_buf}

        # Humming dense 3-bit round-trip check on trained checkpoint-2 (258/258 layers)
        humming_check = _verify_humming_roundtrip_checkpoint(
            unint_dir / "checkpoint-2", scales_ref, zps_ref, device="cuda:0" if torch.cuda.is_available() else "cpu"
        )
        report["humming_roundtrip_step2"] = humming_check

        # Clean up live model references in parent process before launching resumed subprocess
        state_unint.pop("model", None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2) Clean resumed subprocess: copy checkpoint-1 + sidecar to /tmp/smoke_21b2/resumed and run 1 -> 2
        resumed_dir = scratch_root / "resumed"
        resumed_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(unint_dir / "checkpoint-1", resumed_dir / "checkpoint-1")
        shutil.copyfile(unint_dir / common.QUANTIZER_SIDECAR, resumed_dir / common.QUANTIZER_SIDECAR)
        resumed_metrics = scratch_root / "resumed_metrics.json"
        resume_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "train",
            str(recipe_path),
            "--smoke-metrics",
            str(resumed_metrics),
            *[item for s in sets for item in ("--set", s)],
            "--set", f"dataset={json.dumps(smoke_dataset)}",
            "--set", f"output_dir={json.dumps(str(resumed_dir))}",
            "--set", f"resume_from_checkpoint={json.dumps(str(resumed_dir / 'checkpoint-1'))}",
            "--set", "per_device_train_batch_size=2",
            "--set", "gradient_accumulation_steps=2",
            "--set", "per_device_eval_batch_size=2",
            "--set", "max_steps=2",
            "--set", "warmup_steps=1",
            "--set", "eval_strategy=\"no\"",
            "--set", "eval_on_start=false",
            "--set", "save_strategy=\"steps\"",
            "--set", "save_steps=1",
            "--set", "save_total_limit=3",
            "--set", "save_only_model=false",
            "--set", "logging_steps=1",
            "--set", "logging_first_step=true",
            "--set", "seed=42",
        ]
        res_proc = subprocess.run(resume_cmd, capture_output=True, text=True)
        report["resumed_exit_code"] = res_proc.returncode
        report["resumed_stdout_tail"] = res_proc.stdout[-2000:]
        report["resumed_stderr_tail"] = res_proc.stderr[-2000:]
        if res_proc.returncode != 0:
            raise RuntimeError(f"resumed subprocess failed with exit {res_proc.returncode}")
        resumed_rec = json.loads(resumed_metrics.read_text(encoding="utf-8"))
        report["resumed_metrics"] = resumed_rec

        # Compare step-2 loss, lr, and snapped digest between uninterrupted and resumed!
        unint_step2_logs = [e for e in unint_rec.get("logs", []) if int(e.get("step", -1)) == 2 and "loss" in e]
        res_step2_logs = [e for e in resumed_rec.get("logs", []) if int(e.get("step", -1)) == 2 and "loss" in e]
        u2_loss = float(unint_step2_logs[-1]["loss"]) if unint_step2_logs else None
        r2_loss = float(res_step2_logs[-1]["loss"]) if res_step2_logs else None
        u2_lr = float(unint_step2_logs[-1]["learning_rate"]) if unint_step2_logs else None
        r2_lr = float(res_step2_logs[-1]["learning_rate"]) if res_step2_logs else None
        res_humming = _verify_humming_roundtrip_checkpoint(
            resumed_dir / "checkpoint-2", scales_ref, zps_ref, device="cuda:0" if torch.cuda.is_available() else "cpu"
        )
        loss_gap = None if (u2_loss is None or r2_loss is None) else abs(u2_loss - r2_loss)
        lr_equal = u2_lr is not None and r2_lr is not None and u2_lr == r2_lr
        snaps_identical = res_humming["snapped_decoder_linear_sha256"] == humming_check["snapped_decoder_linear_sha256"]
        report["resume_parity"] = {
            "uninterrupted_step2_loss": u2_loss,
            "resumed_step2_loss": r2_loss,
            "step2_loss_abs_diff": loss_gap,
            "uninterrupted_step2_lr": u2_lr,
            "resumed_step2_lr": r2_lr,
            "lr_exact_match": lr_equal,
            "uninterrupted_step2_snap_sha256": humming_check["snapped_decoder_linear_sha256"],
            "resumed_step2_snap_sha256": res_humming["snapped_decoder_linear_sha256"],
            "step2_snaps_bit_exact": snaps_identical,
            "resumed_global_step": resumed_rec.get("global_step"),
            "passed": bool(
                resumed_rec.get("global_step") == 2
                and lr_equal
                and loss_gap is not None
                and loss_gap <= 0.01
            ),
        }

        grads_all = unint_rec.get("gradients", []) + resumed_rec.get("gradients", [])
        grads_ok = bool(grads_all) and all(
            g["wrapped"] == EXPECTED_WRAPPED_LINEARS
            and g["with_gradient"] == EXPECTED_WRAPPED_LINEARS
            and g["finite"] == EXPECTED_WRAPPED_LINEARS
            and g["nonzero"] == EXPECTED_WRAPPED_LINEARS
            and g["affine_buffer_nonzero_grads"] == 0
            and g["non_decoder_nonzero_grads"] == 0
            for g in grads_all
        )
        peak_reserved = max(
            (s["peak_reserved"] for rec in (unint_rec, resumed_rec) for s in rec.get("steps", []) if s.get("peak_reserved")),
            default=0,
        )
        report["summary_gates"] = {
            "step0_parity_passed": report["step0_parity_passed"],
            "live_header_mask_passed": bool(header_proof.get("passed")),
            "gradients_and_frozen_audit_passed": grads_ok,
            "peak_reserved_bytes": peak_reserved,
            "peak_reserved_gb": round(peak_reserved / 1e9, 2),
            "vram_under_125gb": 0 < peak_reserved < VRAM_LIMIT_BYTES,
            "resume_parity_passed": bool(report["resume_parity"]["passed"]),
            "humming_roundtrip_passed": bool(humming_check["passed"]),
        }
        report["passed"] = all(
            bool(v)
            for k, v in report["summary_gates"].items()
            if k not in ("peak_reserved_bytes", "peak_reserved_gb")
        )
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"[:1000]
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        if scratch_root.exists():
            shutil.rmtree(scratch_root, ignore_errors=True)
        report["tmp_cleaned"] = not scratch_root.exists()
        report["seconds"] = round(time.monotonic() - started, 1)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# In-Modal Step-125 Gate & Final Pin + Health + Export + Humming Parity
# ---------------------------------------------------------------------------


def _code_flip_summary(
    ckpt_dir: Path,
    ref_dir: Path,
    scales_by_path: Mapping[str, Tensor],
    zero_points_by_path: Mapping[str, Tensor],
    *,
    device: str,
) -> dict[str, Any]:
    """Compare asymmetric W3 codes & master weights between ``ckpt_dir`` and ``ref_dir``."""
    ckpt_h: dict[str, Any] = {}
    ref_h: dict[str, Any] = {}
    for file in sorted(ckpt_dir.glob(f"*{WEIGHT_SUFFIX}")):
        h = safe_open(str(file), framework="pt")
        for k in h.keys():
            ckpt_h[k] = h
    for file in sorted(ref_dir.glob(f"*{WEIGHT_SUFFIX}")):
        h = safe_open(str(file), framework="pt")
        for k in h.keys():
            ref_h[k] = h

    total_elems = 0
    flipped_codes = 0
    layers_flipped = 0
    master_diff_sq = 0.0
    master_ref_sq = 0.0
    for path in sorted(scales_by_path):
        key = f"{path}.weight"
        w_cur = ckpt_h[key].get_tensor(key).to(device)
        w_ref = ref_h[key].get_tensor(key).to(device)
        sc = scales_by_path[path].to(device)
        zp = zero_points_by_path[path].to(device)
        s_cur = snap_affine_weight(w_cur, sc, zp, AFFINE_GROUP_SIZE)
        s_ref = snap_affine_weight(w_ref, sc, zp, AFFINE_GROUP_SIZE)
        flips = int((s_cur.codes != s_ref.codes).sum().item())
        flipped_codes += flips
        total_elems += int(s_cur.codes.numel())
        layers_flipped += int(flips > 0)
        diff = w_cur.float() - w_ref.float()
        master_diff_sq += float(diff.square().sum().item())
        master_ref_sq += float(w_ref.float().square().sum().item())

    return {
        "layers": len(scales_by_path),
        "layers_with_code_flips": layers_flipped,
        "total_elements": total_elems,
        "flipped_codes": flipped_codes,
        "code_flip_rate": flipped_codes / total_elems if total_elems else 0.0,
        "relative_master_sq_change": master_diff_sq / max(master_ref_sq, 1e-30),
    }


def run_gate_step(
    checkpoint: Path,
    recipe_path: Path,
    prompts_jsonl: Path,
    out_json: Path,
    *,
    max_new_tokens: int = 1024,
) -> dict[str, Any]:
    """In-Modal Step-125 health + 16-prompt behavioral gate + code-flip & buffer invariance check."""
    import grpo_pilot  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from evaluation.parsing import compute_degenerate_loop_rate, extract_boxed_answer  # noqa: PLC0415
    from integrations.halo.runtime_patch import gemma4_attn_implementation  # noqa: PLC0415

    started = time.monotonic()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    halo, edge = common.load_recipe(recipe_path)
    plan = validate_affine_qad_recipe(halo, edge)

    prompts = [json.loads(ln) for ln in prompts_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    config = transformers.AutoConfig.from_pretrained(checkpoint)
    tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0
    model = transformers.AutoModelForCausalLM.from_pretrained(
        checkpoint, attn_implementation=gemma4_attn_implementation(config, "sdpa"), dtype=torch.bfloat16
    )
    pre = build_affine_module_manifest(
        model, group_size=AFFINE_GROUP_SIZE, allowed_target_prefixes=tuple(plan["quantizer"]["allowed_target_prefixes"])
    )
    expected_shapes = {
        m["path"]: (int(m["weight_shape"][0]), int(m["weight_shape"][1]) // AFFINE_GROUP_SIZE)
        for m in pre["modules"]
        if m["quantized"]
    }
    scales, zps, _ = verify_affine_params(
        plan["affine_params_file"], plan["affine_params_sha256"], expected_shapes, group_size=AFFINE_GROUP_SIZE
    )
    buf_check = verify_checkpoint_buffers_unchanged(checkpoint, scales, zps)
    flip_check = _code_flip_summary(checkpoint, Path(plan["start_checkpoint"]), scales, zps, device=device)

    wrap_decoder_linears_affine(
        model, scales, zps, group_size=AFFINE_GROUP_SIZE, allowed_target_prefixes=tuple(plan["quantizer"]["allowed_target_prefixes"])
    )
    model = model.to(device).eval()
    snap_sha = wrapped_affine_snap_sha256(model, device=device)

    with torch.no_grad():
        for name, mod in list(model.named_modules()):
            if isinstance(mod, AffineSTEQuantizedLinear):
                parent_name, _, leaf = name.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                setattr(parent, leaf, AffineSnappedLinear.from_affine_ste_linear(mod).to(device))

    eos_ids = [1, 106, 50]
    rendered = [p["prompt"] for p in prompts]
    enc = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    prompt_len = enc["input_ids"].shape[1]
    with torch.inference_mode():
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )

    records = []
    token_id_lists = []
    for req, seq in zip(prompts, gen):
        comp_ids = seq[prompt_len:].tolist()
        while comp_ids and comp_ids[-1] == tokenizer.pad_token_id:
            comp_ids.pop()
        text = tokenizer.decode(comp_ids, skip_special_tokens=False)
        cat = req["id"].split("::", 1)[0]
        dup_headers = text.count(GEMMA4_MODEL_HEADER_TEXT)
        stutter = grpo_pilot.opens_thought_twice(text)
        collapsed = grpo_pilot.is_collapsed(text)
        boxed = extract_boxed_answer(text) if cat == "dev_math" else None
        token_id_lists.append(comp_ids)
        records.append(
            {
                "id": req["id"],
                "category": cat,
                "num_tokens": len(comp_ids),
                "empty": not text.strip(),
                "duplicate_model_headers": dup_headers,
                "stutter": stutter,
                "collapsed": collapsed,
                "has_boxed": boxed is not None if cat == "dev_math" else None,
                "boxed": boxed,
                "text_head": text[:200],
                "text_tail": text[-250:],
            }
        )

    loop = compute_degenerate_loop_rate(token_id_lists)
    empty_count = sum(r["empty"] for r in records)
    dup_count = sum(r["duplicate_model_headers"] for r in records)
    stutters = sum(r["stutter"] for r in records)
    collapsed_count = sum(r["collapsed"] for r in records)
    math_recs = [r for r in records if r["category"] == "dev_math"]
    boxed_count = sum(bool(r["has_boxed"]) for r in math_recs)
    code_flip_ok = flip_check["code_flip_rate"] <= 0.25
    healthy = empty_count == 0 and stutters == 0 and collapsed_count == 0 and code_flip_ok

    report = {
        "checkpoint": str(checkpoint),
        "snapped_decoder_linear_sha256": snap_sha,
        "wrapped_linears": EXPECTED_WRAPPED_LINEARS,
        "buffer_invariance": buf_check,
        "code_flips_vs_start": flip_check,
        "code_flip_under_25pct": code_flip_ok,
        "max_new_tokens": max_new_tokens,
        "num_prompts": len(records),
        "empty_count": empty_count,
        "duplicate_model_header_total": dup_count,
        "stutters": stutters,
        "collapsed": collapsed_count,
        "degenerate_loop_rate": loop["degenerate_loop_rate"],
        "math_boxed_count": f"{boxed_count}/{len(math_recs)}",
        "healthy": healthy,
        "seconds": round(time.monotonic() - started, 1),
        "records": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"gate_step healthy={healthy} flips={flip_check['code_flip_rate']:.4%} empty={empty_count} "
        f"dup_headers={dup_count} stutters={stutters} collapsed={collapsed_count} "
        f"math_boxed={boxed_count}/{len(math_recs)} sha={snap_sha[:16]} in {report['seconds']} s",
        flush=True,
    )
    return report


def _pin_directory(src: Path, dst: Path) -> dict[str, Any]:
    """Copy a checkpoint directory + its sidecar to a pinned path and record per-file SHA-256 digests."""
    if not src.is_dir():
        raise FileNotFoundError(f"source checkpoint missing: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    sidecar = common.find_checkpoint_sidecar(src)
    if sidecar is not None and not (dst / common.QUANTIZER_SIDECAR).is_file():
        shutil.copyfile(sidecar, dst / common.QUANTIZER_SIDECAR)
    lines = []
    digests = {}
    for file in sorted(dst.iterdir()):
        if file.is_file() and file.name != "pinned_sha256.txt":
            sha = file_sha256(file)
            digests[file.name] = sha
            lines.append(f"{sha}  ./{file.name}")
    (dst / "pinned_sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"src": str(src), "pinned": str(dst), "files": digests}


def run_pin_and_export(
    checkpoint: Path,
    pinned_dir: Path,
    export_dir: Path,
    recipe_path: Path,
    probe_rows_path: Path,
    stock_dir: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Pin final checkpoint, verify buffers/code-flips/Humming parity, measure full-vocab KL, and export snapped BF16."""
    import export_w3_ptq  # noqa: PLC0415
    import three_way_scorer as scorer  # noqa: PLC0415
    import w3_rep_screen as rep  # noqa: PLC0415

    started = time.monotonic()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    halo, edge = common.load_recipe(recipe_path)
    plan = validate_affine_qad_recipe(halo, edge)

    pin_info = _pin_directory(checkpoint, pinned_dir)
    targets = rep.target_paths()
    src = rep.TensorSource(pinned_dir)
    expected_shapes = {
        path: (src.shape(f"{path}.weight")[0], src.shape(f"{path}.weight")[1] // AFFINE_GROUP_SIZE) for path in targets
    }
    scales, zps, params_binding = verify_affine_params(
        plan["affine_params_file"], plan["affine_params_sha256"], expected_shapes, group_size=AFFINE_GROUP_SIZE
    )
    buf_check = verify_checkpoint_buffers_unchanged(pinned_dir, scales, zps)
    flip_check = _code_flip_summary(pinned_dir, Path(plan["start_checkpoint"]), scales, zps, device=device)
    humming_check = _verify_humming_roundtrip_checkpoint(pinned_dir, scales, zps, device=device)

    # Write clean servable BF16 snapped export (plain BF16 weights, NO affine_scales/affine_zero_points keys!)
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    snapped_weights: dict[str, Tensor] = {}
    for path in targets:
        key = f"{path}.weight"
        w = src.get(key).to(device)
        snap = snap_affine_weight(w, scales[path].to(device), zps[path].to(device), AFFINE_GROUP_SIZE)
        verify_affine_on_grid(snap)
        snapped_weights[key] = snap.snapped_weight.to("cpu").contiguous()

    replaced = 0
    dropped_buffers = 0
    for file in sorted(pinned_dir.glob(f"*{WEIGHT_SUFFIX}")):
        with safe_open(str(file), framework="pt") as handle:
            metadata = handle.metadata()
        tensors = load_file(str(file))
        clean_tensors: dict[str, Tensor] = {}
        for key, tensor in tensors.items():
            if key.endswith(AFFINE_SCALES_SUFFIX) or key.endswith(AFFINE_ZP_SUFFIX):
                dropped_buffers += 1
                continue
            if key in snapped_weights:
                clean_tensors[key] = snapped_weights[key]
                replaced += 1
            else:
                clean_tensors[key] = tensor
        save_file(clean_tensors, str(export_dir / file.name), metadata=metadata)
    if replaced != EXPECTED_WRAPPED_LINEARS:
        raise ValueError(f"expected {EXPECTED_WRAPPED_LINEARS} replaced weights in export, got {replaced}")
    aux_copied = export_w3_ptq.copy_auxiliary_files(str(stock_dir), None, export_dir)
    stored_sha = stored_snap_sha256(export_dir, targets)
    if stored_sha != humming_check["snapped_decoder_linear_sha256"]:
        raise ValueError(
            f"stored export snap SHA {stored_sha} != live/Humming snap SHA {humming_check['snapped_decoder_linear_sha256']}"
        )
    export_file_sha = file_sha256(export_dir / "model.safetensors")

    # Full-vocab KL(pT || pQ) & KL(pM || pQ) on probe_rows.jsonl (52,021 scored tokens)
    rows = scorer.read_rows(probe_rows_path)
    positions = [scorer.validate_row(row) for row in rows]
    tokens = [torch.tensor(row["input_ids"], dtype=torch.int64)[spans] for row, spans in zip(rows, positions)]
    groups = [str(row.get("group", "all")) for row in rows]

    teacher_model = rep.load_model(stock_dir, device)
    teacher_trace = rep.trace_loaded(teacher_model, "teacher", rows, positions, device)
    del teacher_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    master_model = rep.load_model(pinned_dir, device)
    master_trace = rep.trace_loaded(master_model, "master", rows, positions, device)
    kl_t_master = rep.kl_summary(teacher_trace, master_trace, tokens, groups)
    # Install snapped weights in-place for exact snapped KL
    with torch.no_grad():
        for key, tensor in snapped_weights.items():
            master_model.get_submodule(key.removesuffix(".weight")).weight.copy_(tensor.to(device))
    snapped_trace = rep.trace_loaded(master_model, "snapped_21b2", rows, positions, device)
    kl_t_snapped = rep.kl_summary(teacher_trace, snapped_trace, tokens, groups)
    kl_m_snapped = rep.kl_summary(master_trace, snapped_trace, tokens, groups)
    del master_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report = {
        "stage": "pin_and_export_21b2",
        "pinned": pin_info,
        "export_dir": str(export_dir),
        "export_model_safetensors_sha256": export_file_sha,
        "export_replaced_linears": replaced,
        "export_dropped_buffer_keys": dropped_buffers,
        "export_auxiliary_files": aux_copied,
        "snapped_decoder_linear_sha256": stored_sha,
        "affine_params_binding": params_binding,
        "buffer_invariance": buf_check,
        "code_flips_vs_start": flip_check,
        "humming_dense_int3_roundtrip": humming_check,
        "kl_teacher_vs_master": kl_t_master,
        "kl_teacher_vs_snapped": kl_t_snapped,
        "kl_master_vs_snapped": kl_m_snapped,
        "passed": bool(
            humming_check["passed"]
            and buf_check["scales_identical"]
            and buf_check["zero_points_identical"]
            and stored_sha == humming_check["snapped_decoder_linear_sha256"]
        ),
        "seconds": round(time.monotonic() - started, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        f"pin_and_export passed={report['passed']} flips={flip_check['code_flip_rate']:.4%} "
        f"KL(pT||pQ)={kl_t_snapped['all']['mean_kl']:.4f} KL(pM||pQ)={kl_m_snapped['all']['mean_kl']:.4f} "
        f"top1_T={kl_t_snapped['all']['same_top_token_as_the_teacher']:.4f} sha={stored_sha[:16]} "
        f"humming_exact={humming_check['exact_layers']}/{humming_check['layers_checked']}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train", help="Validate or run native Halo affine W3 QAD")
    tr.add_argument("recipe", type=Path)
    tr.add_argument("--dry-run-config", action="store_true")
    tr.add_argument("--set", action="append", default=[])
    tr.add_argument("--smoke-metrics", type=Path, default=None)
    tr.add_argument("--stop-at-step", type=int, default=None)
    tr.add_argument("--abort-if-eval-loss-above", type=float, default=None)
    tr.add_argument("--abort-at-step", type=int, default=None)
    tr.add_argument("--abort-if-eval-loss-jump-above", type=float, default=None)
    tr.add_argument("overrides", nargs="*")

    sm = sub.add_parser("gpu-smoke", help="Run mandatory 2-step native QAD GPU smoke")
    sm.add_argument("--recipe", type=Path, required=True)
    sm.add_argument("--set", action="append", default=[])
    sm.add_argument("--out", type=Path, required=True)

    gt = sub.add_parser("gate-step", help="Run in-Modal Step-125 behavioral + code-flip + buffer gate")
    gt.add_argument("--checkpoint", type=Path, required=True)
    gt.add_argument("--recipe", type=Path, required=True)
    gt.add_argument("--prompts", type=Path, required=True)
    gt.add_argument("--max-new-tokens", type=int, default=1024)
    gt.add_argument("--out", type=Path, required=True)

    pe = sub.add_parser("pin-and-export", help="Pin checkpoint, verify Humming parity + KL, export snapped BF16")
    pe.add_argument("--checkpoint", type=Path, required=True)
    pe.add_argument("--pinned", type=Path, required=True)
    pe.add_argument("--export-dir", type=Path, required=True)
    pe.add_argument("--recipe", type=Path, required=True)
    pe.add_argument("--probe-rows", type=Path, required=True)
    pe.add_argument("--stock-dir", type=Path, required=True)
    pe.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        halo, edge = common.load_recipe(args.recipe)
        try:
            common.apply_sets(halo, args.set)
            plan = validate_affine_qad_recipe(halo, edge)
        except common.RecipeError as error:
            for problem in error.problems:
                print(f"recipe problem: {problem}")
            return 2
        print(json.dumps(plan, indent=2))
        if args.dry_run_config:
            print("dry run: the affine QAD recipe is valid; nothing was loaded")
            return 0
        state = run_halo_affine_qad(
            halo,
            plan,
            args.overrides,
            smoke_metrics=args.smoke_metrics,
            stop_at_step=args.stop_at_step,
            abort_above_eval_loss=args.abort_if_eval_loss_above,
            abort_at_step=args.abort_at_step,
            abort_eval_loss_jump=args.abort_if_eval_loss_jump_above,
        )
        if state.get("aborted"):
            print(f"ABORTED at {state['aborted']}")
            return 1
        print(f"wrapped {state['manifest']['wrap']['num_wrapped_modules']} affine decoder linears; finished")
        stopped = state.get("stopped_at_step")
        print(f"stopped at step {stopped}" if stopped else f"ran to step {state.get('final_step')}")
        print(f"final checkpoint: {state.get('final_checkpoint')}")
        return 1 if state.get("stopped_without_checkpoint") else 0

    if args.command == "gpu-smoke":
        res = run_gpu_smoke(args.recipe, args.out, sets=args.set)
        print(json.dumps({k: v for k, v in res.items() if k not in ("uninterrupted_metrics", "resumed_metrics")}, indent=2, default=str))
        return 0 if res.get("passed") else 1

    if args.command == "gate-step":
        res = run_gate_step(
            args.checkpoint, args.recipe, args.prompts, args.out, max_new_tokens=args.max_new_tokens
        )
        return 0 if res.get("healthy") else 1

    if args.command == "pin-and-export":
        res = run_pin_and_export(
            args.checkpoint, args.pinned, args.export_dir, args.recipe, args.probe_rows, args.stock_dir, args.out
        )
        return 0 if res.get("passed") else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
