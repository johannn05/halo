"""Master-shadow training checkpoints: save, resume and warm-start fork.

A training checkpoint holds the trainable master shadow weights together with
everything needed to continue the run exactly: optimizer state (Adam moments
and the stochastic-rounding generators), LR schedule state and the state of
every global random number generator (torch CPU and CUDA, Python ``random``
and NumPy). It is
tagged ``master_shadow_bf16`` and is a different artifact from the snapped
checkpoints written by :func:`quantization.ste.export_snapped_checkpoint`,
which hold only grid values.

Master weights cannot be recovered from snapped weights: snapping discards
the sub-grid information that the optimizer accumulates. Every loader here
therefore refuses snapped checkpoints.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Union

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer

from quantization.ste import STEQuantizedLinear, quantization_levels

MASTER_CHECKPOINT_FORMAT = "master_shadow_bf16"
_MASTER_CHECKPOINT_VERSION = 1


def _check_grid(model: nn.Module, bits: int, group_size: int, where: str) -> None:
    """Every quantized layer in ``model`` must use the stated grid."""
    for name, module in model.named_modules():
        if isinstance(module, STEQuantizedLinear):
            if (module.bits, module.group_size) != (bits, group_size):
                raise ValueError(
                    f"{where}: layer {name!r} uses W{module.bits} g={module.group_size}, "
                    f"but the checkpoint is tagged W{bits} g={group_size}"
                )


def capture_rng_state() -> dict[str, Any]:
    """State of every global random number generator, as plain containers.

    The Python ``random`` state and the NumPy legacy global state are stored
    as lists, ints, floats and strings, so the checkpoint still loads with
    ``torch.load(..., weights_only=True)``. Generators owned by other objects
    (``numpy.random.default_rng`` instances, the optimizer's rounding
    generators) are not global state; the optimizer saves its own.
    """
    version, internal, gauss_next = random.getstate()
    name, key, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python_random": {
            "version": int(version),
            "state": [int(value) for value in internal],
            "gauss_next": None if gauss_next is None else float(gauss_next),
        },
        "numpy_random": {
            "bit_generator": str(name),
            "key": [int(value) for value in key],
            "pos": int(position),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached_gaussian),
        },
    }


def restore_rng_state(rng_state: Mapping[str, Any]) -> None:
    """Restore the generators saved by :func:`capture_rng_state`.

    Entries missing from ``rng_state`` (a checkpoint written before they were
    recorded) are left untouched.
    """
    torch.set_rng_state(rng_state["torch_cpu"])
    if rng_state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
    python_state = rng_state.get("python_random")
    if python_state is not None:
        random.setstate(
            (python_state["version"], tuple(python_state["state"]), python_state["gauss_next"])
        )
    numpy_state = rng_state.get("numpy_random")
    if numpy_state is not None:
        np.random.set_state(
            (
                numpy_state["bit_generator"],
                np.asarray(numpy_state["key"], dtype=np.uint32),
                numpy_state["pos"],
                numpy_state["has_gauss"],
                numpy_state["cached_gaussian"],
            )
        )


def save_training_checkpoint(
    path: Union[str, Path],
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Optional[Any] = None,
    step: int,
    version_id: int,
    arm_name: str,
    bits: int = 3,
    group_size: int = 128,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Write a resumable master-shadow checkpoint and return its metadata.

    ``step`` is the number of completed optimizer steps and ``version_id``
    the policy version of the weights being saved. ``bits`` and
    ``group_size`` must match every quantized layer in ``model``.
    """
    quantization_levels(bits)
    _check_grid(model, bits, group_size, "save")
    metadata = {
        "step": int(step),
        "version_id": int(version_id),
        "arm_name": str(arm_name),
        "bits": int(bits),
        "group_size": int(group_size),
        "torch_version": str(torch.__version__),
    }
    if extra_metadata:
        overlap = sorted(set(extra_metadata) & set(metadata))
        if overlap:
            raise ValueError(f"extra_metadata overrides reserved keys: {overlap}")
        metadata.update(extra_metadata)

    payload = {
        "format": MASTER_CHECKPOINT_FORMAT,
        "format_version": _MASTER_CHECKPOINT_VERSION,
        "contains_master_shadow_weights": True,
        "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": None if scheduler is None else scheduler.state_dict(),
        "rng_state": capture_rng_state(),
        "metadata": metadata,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return dict(metadata)


def _read_master_checkpoint(path: Union[str, Path]) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: not a training checkpoint")
    fmt = payload.get("format")
    if payload.get("contains_master_shadow_weights") is not True or fmt != MASTER_CHECKPOINT_FORMAT:
        raise ValueError(
            f"{path}: expected a {MASTER_CHECKPOINT_FORMAT!r} checkpoint with master shadow "
            f"weights, got format {fmt!r}. Master weights cannot be reconstructed from "
            "snapped grid weights."
        )
    if payload.get("format_version") != _MASTER_CHECKPOINT_VERSION:
        raise ValueError(f"{path}: unsupported checkpoint version {payload.get('format_version')!r}")
    return payload


def load_training_checkpoint(
    path: Union[str, Path],
    *,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[Any] = None,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Restore a run from a master-shadow checkpoint and return its metadata.

    Loads the master weights into ``model`` and, when given, the optimizer
    and scheduler states. With ``restore_rng`` the torch CPU (and CUDA, when
    saved and available), Python ``random`` and NumPy global RNG states are
    restored as well. Raises
    ``ValueError`` for snapped checkpoints or a mismatched quantization grid.
    """
    payload = _read_master_checkpoint(path)
    metadata = dict(payload["metadata"])
    _check_grid(model, metadata["bits"], metadata["group_size"], "load")
    model.load_state_dict(payload["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None:
        if payload["scheduler_state"] is None:
            raise ValueError(f"{path}: checkpoint has no scheduler state")
        scheduler.load_state_dict(payload["scheduler_state"])
    if restore_rng:
        restore_rng_state(payload["rng_state"])
    return metadata


def fork_from_warm_start(
    warm_start_path: Union[str, Path],
    *,
    model: nn.Module,
    optimizer_factory: Callable[[nn.Module], Optimizer],
    scheduler_factory: Optional[Callable[[Optimizer], Any]] = None,
    arm_name: str,
) -> tuple[Optimizer, Optional[Any], dict[str, Any]]:
    """Start a recovery arm from the shared warm-start checkpoint.

    Loads the exact master shadow weights into ``model``, then builds a new
    optimizer and, if requested, a new LR schedule. Nothing else is carried
    over: Adam moments, the schedule position and RNG state all start fresh.
    Raises ``ValueError`` for a snapped checkpoint, or if a factory returns
    an optimizer or scheduler that has already been stepped.

    Returns ``(optimizer, scheduler, fork_metadata)``.
    """
    payload = _read_master_checkpoint(warm_start_path)
    parent = payload["metadata"]
    _check_grid(model, parent["bits"], parent["group_size"], "fork")
    model.load_state_dict(payload["model_state"])

    optimizer = optimizer_factory(model)
    if len(optimizer.state) != 0:
        raise ValueError("optimizer_factory must return a fresh optimizer with no accumulated state")
    scheduler = None
    if scheduler_factory is not None:
        scheduler = scheduler_factory(optimizer)
        if getattr(scheduler, "last_epoch", 0) != 0:
            raise ValueError("scheduler_factory must return a schedule positioned at step 0")

    fork_metadata = {
        "arm_name": str(arm_name),
        "step": 0,
        "version_id": parent["version_id"],
        "bits": parent["bits"],
        "group_size": parent["group_size"],
        "parent_arm_name": parent["arm_name"],
        "parent_step": parent["step"],
        "parent_version_id": parent["version_id"],
        "optimizer_reset": True,
        "lr_schedule_reset": scheduler is not None,
    }
    return optimizer, scheduler, fork_metadata
