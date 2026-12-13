"""Sharded on-disk cache of teacher traces for quantization-aware distillation.

Implements the QAD teacher cache of ``docs/preregistration.md`` section 3.4.
For every cached teacher trace the cache holds the token ids, the completion
mask, the full-vocabulary teacher entropy and the teacher's top-k
log-probabilities with their vocabulary indices. Top-k is 64 by default and
128 when the coverage gate requires the fallback.

Layout of a cache directory::

    cache_manifest.json
    shards/shard_00000.safetensors          # "safetensors" storage
    shards/shard_00000/<array>.npy          # "npy" storage

Within a shard the traces are concatenated along the first axis. A trace of
``seq_len`` tokens contributes ``seq_len`` entries to ``token_ids`` and
``seq_len - 1`` rows (one per predicted position, aligned with
``token_ids[1:]``) to every other array:

==================  =========  ==========================
array               dtype      shape
==================  =========  ==========================
``token_ids``       int32      ``[N_tokens]``
``completion_mask`` uint8      ``[N_pred]``
``teacher_entropy`` float32    ``[N_pred]`` (nats)
``topk_logprobs``   float16    ``[N_pred, top_k]``
``topk_indices``    int32      ``[N_pred, top_k]``
``topk_mass``       float32    ``[N_pred]``
==================  =========  ==========================

``topk_logprobs`` are full-vocabulary log-probabilities, not renormalized.
``topk_mass`` is their retained probability mass, computed in float32 before
the float16 cast.

The manifest records the per-trace offsets and a SHA-256 checksum for every
shard file. Nothing is pickled: shards are safetensors files or plain
uncompressed ``.npy`` arrays, both of which are read through a memory map so
that a single trace can be fetched without loading its shard.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor

from objectives.eopd import (
    QAD_COVERAGE_HIGH_ENTROPY_TOP_PCT,
    QAD_COVERAGE_MIN_P10_MASS,
    QAD_DEFAULT_TOP_K,
    QAD_FALLBACK_TOP_K,
    check_qad_cache_coverage_gate,
)

CACHE_MANIFEST_NAME = "cache_manifest.json"
CACHE_FORMAT_VERSION = 1
CACHE_STORAGE_FORMAT = "fp16_logprobs_int32_indices"
CACHE_STORAGE_BACKENDS = ("safetensors", "npy")
DEFAULT_TRACES_PER_SHARD = 256

CACHE_DTYPES: dict[str, torch.dtype] = {
    "token_ids": torch.int32,
    "completion_mask": torch.uint8,
    "teacher_entropy": torch.float32,
    "topk_logprobs": torch.float16,
    "topk_indices": torch.int32,
    "topk_mass": torch.float32,
}
_DTYPE_NAMES = {name: str(dtype).replace("torch.", "") for name, dtype in CACHE_DTYPES.items()}
_INT32_MAX = 2**31 - 1
_SHARD_DIR = "shards"


def safetensors_available() -> bool:
    """Whether the optional ``safetensors`` package can be imported."""
    return importlib.util.find_spec("safetensors") is not None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_storage(storage: str) -> str:
    if storage == "auto":
        return "safetensors" if safetensors_available() else "npy"
    if storage not in CACHE_STORAGE_BACKENDS:
        raise ValueError(f"storage must be 'auto' or one of {CACHE_STORAGE_BACKENDS}, got {storage!r}")
    if storage == "safetensors" and not safetensors_available():
        raise ImportError("storage='safetensors' requires the safetensors package")
    return storage


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


class TeacherCacheWriter:
    """Write teacher traces to a sharded cache directory.

    Add traces one at a time with :meth:`add_trace`; a shard is written every
    ``traces_per_shard`` traces. :meth:`finalize` writes the last shard and
    the manifest, and is called automatically when the writer is used as a
    context manager and the block exits without an error. A cache without a
    manifest is incomplete and cannot be opened.

    ``storage`` is ``"safetensors"``, ``"npy"`` or ``"auto"`` (safetensors
    when installed). ``metadata`` is copied into the manifest and should
    identify the teacher checkpoint, the prompt split and the scoring
    settings.
    """

    def __init__(
        self,
        cache_dir: Union[str, Path],
        *,
        top_k: int = QAD_DEFAULT_TOP_K,
        traces_per_shard: int = DEFAULT_TRACES_PER_SHARD,
        storage: str = "auto",
        metadata: Optional[Mapping[str, Any]] = None,
        overwrite: bool = False,
    ) -> None:
        if top_k not in (QAD_DEFAULT_TOP_K, QAD_FALLBACK_TOP_K):
            raise ValueError(
                f"top_k must be {QAD_DEFAULT_TOP_K} (default) or {QAD_FALLBACK_TOP_K} (fallback), got {top_k!r}"
            )
        if traces_per_shard < 1:
            raise ValueError("traces_per_shard must be at least 1")
        self.cache_dir = Path(cache_dir)
        self.top_k = top_k
        self.traces_per_shard = traces_per_shard
        self.storage = _resolve_storage(storage)
        self.metadata = json.loads(json.dumps(dict(metadata or {})))

        manifest_path = self.cache_dir / CACHE_MANIFEST_NAME
        shard_dir = self.cache_dir / _SHARD_DIR
        if manifest_path.exists() or shard_dir.exists():
            if not overwrite:
                raise FileExistsError(f"{self.cache_dir} already holds a teacher cache; pass overwrite=True")
            manifest_path.unlink(missing_ok=True)
            shutil.rmtree(shard_dir, ignore_errors=True)
        shard_dir.mkdir(parents=True, exist_ok=True)

        self._buffer: dict[str, list[Tensor]] = {name: [] for name in CACHE_DTYPES}
        self._buffered_traces = 0
        self._buffered_tokens = 0
        self._buffered_pred = 0
        self._shards: list[dict[str, Any]] = []
        self._traces: list[dict[str, int]] = []
        self._total_tokens = 0
        self._total_active = 0
        self._finalized = False

    def __enter__(self) -> "TeacherCacheWriter":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc_type is None:
            self.finalize()

    def __len__(self) -> int:
        return len(self._traces)

    def add_trace(
        self,
        token_ids: Tensor,
        prompt_len: int,
        completion_mask: Tensor,
        teacher_entropy: Tensor,
        topk_logprobs: Tensor,
        topk_indices: Tensor,
        topk_mass: Optional[Tensor] = None,
    ) -> int:
        """Append one trace and return its index.

        ``token_ids`` is ``[seq_len]`` and holds prompt and completion.
        ``completion_mask``, ``teacher_entropy`` and ``topk_mass`` are
        ``[seq_len - 1]``; ``topk_logprobs`` and ``topk_indices`` are
        ``[seq_len - 1, top_k]``, as returned for one sequence by
        ``objectives.score_teacher_chunked``. ``topk_mass`` defaults to the
        mass of the float32 ``topk_logprobs``.
        """
        if self._finalized:
            raise RuntimeError("the cache has been finalized")
        token_ids = torch.as_tensor(token_ids).detach().cpu()
        if token_ids.ndim != 1 or token_ids.numel() < 2:
            raise ValueError("token_ids must be a 1D sequence of at least two tokens")
        if token_ids.is_floating_point() or token_ids.dtype == torch.bool:
            raise TypeError("token_ids must be an integer tensor")
        seq_len = token_ids.numel()
        num_pred = seq_len - 1
        if not 1 <= int(prompt_len) <= seq_len:
            raise ValueError(f"prompt_len must lie in [1, {seq_len}], got {prompt_len!r}")
        if int(token_ids.min()) < 0 or int(token_ids.max()) > _INT32_MAX:
            raise ValueError("token_ids fall outside the int32 range")

        mask = torch.as_tensor(completion_mask).detach().cpu()
        entropy = torch.as_tensor(teacher_entropy).detach().cpu().to(torch.float32)
        logprobs = torch.as_tensor(topk_logprobs).detach().cpu().to(torch.float32)
        indices = torch.as_tensor(topk_indices).detach().cpu()
        if mask.shape != (num_pred,) or entropy.shape != (num_pred,):
            raise ValueError(f"completion_mask and teacher_entropy must have shape [{num_pred}]")
        if logprobs.shape != (num_pred, self.top_k) or indices.shape != (num_pred, self.top_k):
            raise ValueError(f"topk_logprobs and topk_indices must have shape [{num_pred}, {self.top_k}]")
        if not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError("completion_mask must be binary")
        if indices.is_floating_point() or int(indices.min()) < 0 or int(indices.max()) > _INT32_MAX:
            raise ValueError("topk_indices must be non-negative integers in the int32 range")
        if not bool(torch.isfinite(entropy).all()) or bool((logprobs > 0).any()):
            raise ValueError("teacher_entropy must be finite and topk_logprobs non-positive")

        mass = logprobs.exp().sum(dim=-1) if topk_mass is None else torch.as_tensor(topk_mass).detach().cpu().to(torch.float32)
        if mass.shape != (num_pred,):
            raise ValueError(f"topk_mass must have shape [{num_pred}]")
        logprobs_fp16 = logprobs.to(torch.float16)
        if not bool(torch.isfinite(logprobs_fp16).all()):
            raise ValueError("topk_logprobs are not finite in float16")

        arrays = {
            "token_ids": token_ids.to(torch.int32),
            "completion_mask": mask.to(torch.uint8),
            "teacher_entropy": entropy,
            "topk_logprobs": logprobs_fp16,
            "topk_indices": indices.to(torch.int32),
            "topk_mass": mass,
        }
        for name, array in arrays.items():
            self._buffer[name].append(array)
        self._traces.append(
            {
                "shard_idx": len(self._shards),
                "start_pos": self._buffered_tokens,
                "pred_start": self._buffered_pred,
                "seq_len": seq_len,
                "prompt_len": int(prompt_len),
            }
        )
        self._buffered_traces += 1
        self._buffered_tokens += seq_len
        self._buffered_pred += num_pred
        self._total_tokens += seq_len
        self._total_active += int(arrays["completion_mask"].sum())
        if self._buffered_traces >= self.traces_per_shard:
            self._flush()
        return len(self._traces) - 1

    def _flush(self) -> None:
        if self._buffered_traces == 0:
            return
        index = len(self._shards)
        arrays = {name: torch.cat(chunks).contiguous() for name, chunks in self._buffer.items()}
        stem = f"shard_{index:05d}"
        files: dict[str, str] = {}
        if self.storage == "safetensors":
            from safetensors.torch import save_file

            relative = f"{_SHARD_DIR}/{stem}.safetensors"
            save_file(arrays, str(self.cache_dir / relative))
            files[relative] = _sha256(self.cache_dir / relative)
        else:
            (self.cache_dir / _SHARD_DIR / stem).mkdir(parents=True, exist_ok=True)
            for name, array in arrays.items():
                relative = f"{_SHARD_DIR}/{stem}/{name}.npy"
                np.save(self.cache_dir / relative, array.numpy(), allow_pickle=False)
                files[relative] = _sha256(self.cache_dir / relative)
        self._shards.append(
            {
                "shard_idx": index,
                "files": files,
                "num_traces": self._buffered_traces,
                "num_tokens": self._buffered_tokens,
                "num_prediction_positions": self._buffered_pred,
            }
        )
        self._buffer = {name: [] for name in CACHE_DTYPES}
        self._buffered_traces = self._buffered_tokens = self._buffered_pred = 0

    def finalize(self) -> dict[str, Any]:
        """Write the last shard and the manifest; returns the manifest."""
        if self._finalized:
            raise RuntimeError("the cache has already been finalized")
        if not self._traces:
            raise ValueError("cannot finalize an empty teacher cache")
        self._flush()
        manifest = {
            "format_version": CACHE_FORMAT_VERSION,
            "storage": self.storage,
            "storage_format": CACHE_STORAGE_FORMAT,
            "top_k": self.top_k,
            "total_traces": len(self._traces),
            "total_tokens": self._total_tokens,
            "total_prediction_positions": self._total_tokens - len(self._traces),
            "total_active_tokens": self._total_active,
            "dtypes": dict(_DTYPE_NAMES),
            "metadata": self.metadata,
            "shards": self._shards,
            "traces": self._traces,
        }
        path = self.cache_dir / CACHE_MANIFEST_NAME
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        self._finalized = True
        return manifest


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


class TeacherCacheReader:
    """Random access to a cache written by :class:`TeacherCacheWriter`.

    Opening the reader loads only the manifest. :meth:`get_trace` maps the
    shard that holds the trace and copies out that trace's rows. Call
    :meth:`verify_checksums` once before training on a cache that has been
    copied between machines.
    """

    def __init__(self, cache_dir: Union[str, Path]) -> None:
        self.cache_dir = Path(cache_dir)
        path = self.cache_dir / CACHE_MANIFEST_NAME
        if not path.exists():
            raise FileNotFoundError(f"no {CACHE_MANIFEST_NAME} in {self.cache_dir}; the cache is missing or incomplete")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("format_version") != CACHE_FORMAT_VERSION:
            raise ValueError(f"unsupported teacher cache version: {manifest.get('format_version')!r}")
        if manifest.get("storage") not in CACHE_STORAGE_BACKENDS:
            raise ValueError(f"unknown teacher cache storage: {manifest.get('storage')!r}")
        if manifest.get("dtypes") != _DTYPE_NAMES:
            raise ValueError("teacher cache dtypes do not match the protocol dtypes")
        if manifest["storage"] == "safetensors" and not safetensors_available():
            raise ImportError("this teacher cache is stored as safetensors; install the safetensors package")
        self.manifest = manifest
        self.storage: str = manifest["storage"]
        self.top_k: int = manifest["top_k"]
        self.total_traces: int = manifest["total_traces"]
        self.total_active_tokens: int = manifest["total_active_tokens"]
        self._traces: list[dict[str, int]] = manifest["traces"]
        self._shards: list[dict[str, Any]] = manifest["shards"]

    def __len__(self) -> int:
        return self.total_traces

    def trace_info(self, index: int) -> dict[str, int]:
        """Manifest entry of one trace: shard, offsets, ``seq_len``, ``prompt_len``."""
        if not -len(self) <= index < len(self):
            raise IndexError(f"trace index {index} out of range for {len(self)} traces")
        return dict(self._traces[index])

    def _read_rows(self, shard: Mapping[str, Any], spans: Mapping[str, tuple[int, int]]) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        if self.storage == "safetensors":
            from safetensors import safe_open

            (relative,) = shard["files"]
            with safe_open(str(self.cache_dir / relative), framework="pt") as handle:
                for name, (start, stop) in spans.items():
                    out[name] = handle.get_slice(name)[start:stop].clone()
        else:
            stem = f"{_SHARD_DIR}/shard_{shard['shard_idx']:05d}"
            for name, (start, stop) in spans.items():
                mapped = np.load(self.cache_dir / f"{stem}/{name}.npy", mmap_mode="r", allow_pickle=False)
                out[name] = torch.from_numpy(np.array(mapped[start:stop]))
                del mapped
        for name, tensor in out.items():
            if tensor.dtype != CACHE_DTYPES[name]:
                raise ValueError(f"{name} is stored as {tensor.dtype}, expected {CACHE_DTYPES[name]}")
        return out

    def get_trace(self, index: int) -> dict[str, Any]:
        """Return one trace as tensors in their stored dtypes.

        Keys: the six cached arrays plus ``seq_len`` and ``prompt_len``.
        Cast ``topk_logprobs`` to float32 and ``topk_indices`` to int64
        before using them in a loss.
        """
        info = self.trace_info(index)
        seq_len = info["seq_len"]
        tokens = (info["start_pos"], info["start_pos"] + seq_len)
        pred = (info["pred_start"], info["pred_start"] + seq_len - 1)
        spans = {name: tokens if name == "token_ids" else pred for name in CACHE_DTYPES}
        trace: dict[str, Any] = self._read_rows(self._shards[info["shard_idx"]], spans)
        if trace["token_ids"].shape[0] != seq_len or trace["topk_logprobs"].shape != (seq_len - 1, self.top_k):
            raise ValueError(f"trace {index} does not match its manifest entry")
        trace["seq_len"] = seq_len
        trace["prompt_len"] = info["prompt_len"]
        return trace

    def verify_checksums(self, strict: bool = True) -> dict[str, Any]:
        """Recompute the SHA-256 of every shard file against the manifest.

        Returns ``{"ok", "num_files", "mismatched", "missing"}``. With
        ``strict`` (the default) a ``ValueError`` is raised when any file is
        missing or differs.
        """
        mismatched, missing, num_files = [], [], 0
        for shard in self._shards:
            for relative, expected in shard["files"].items():
                num_files += 1
                path = self.cache_dir / relative
                if not path.exists():
                    missing.append(relative)
                elif _sha256(path) != expected:
                    mismatched.append(relative)
        report = {
            "ok": not mismatched and not missing,
            "num_files": num_files,
            "mismatched": mismatched,
            "missing": missing,
        }
        if strict and not report["ok"]:
            raise ValueError(
                f"teacher cache failed checksum verification: mismatched={mismatched}, missing={missing}"
            )
        return report

    def run_coverage_gate(
        self,
        trace_indices: Optional[Sequence[int]] = None,
        *,
        high_entropy_top_pct: float = QAD_COVERAGE_HIGH_ENTROPY_TOP_PCT,
        min_p10_mass: float = QAD_COVERAGE_MIN_P10_MASS,
    ) -> dict[str, Any]:
        """Top-k coverage gate over the active tokens of the cached traces.

        Pools ``teacher_entropy`` and ``topk_mass`` over the completion
        tokens of ``trace_indices`` (all traces by default) and applies
        ``objectives.check_qad_cache_coverage_gate``: the 10th percentile of
        retained top-k mass on the highest-entropy 15% of tokens must be at
        least 0.95. The protocol evaluates this gate on ``dev_math`` traces,
        so run it on a cache (or a subset) built from that split.
        """
        indices = range(len(self)) if trace_indices is None else list(trace_indices)
        entropies, masses = [], []
        for index in indices:
            info = self.trace_info(index)
            pred = (info["pred_start"], info["pred_start"] + info["seq_len"] - 1)
            rows = self._read_rows(
                self._shards[info["shard_idx"]],
                {"completion_mask": pred, "teacher_entropy": pred, "topk_mass": pred},
            )
            active = rows["completion_mask"].bool()
            entropies.append(rows["teacher_entropy"][active])
            masses.append(rows["topk_mass"][active])
        if not entropies:
            raise ValueError("coverage gate needs at least one trace")
        report = check_qad_cache_coverage_gate(
            torch.cat(entropies),
            torch.cat(masses),
            high_entropy_top_pct=high_entropy_top_pct,
            min_p10_mass=min_p10_mass,
        )
        report["top_k"] = self.top_k
        report["num_traces"] = len(entropies)
        return report
