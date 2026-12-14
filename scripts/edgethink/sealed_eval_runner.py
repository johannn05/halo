"""Hash-pinned four-model owner-operated sealed evaluation runner (MATH-500 + AIME 2024-2026).

Evaluates Stock BF16, Google Official W4 QAT, Frozen Flagship H3-QAT-4, and Trained W4-4
(conv_w4_marlin_ple_int4) under matched frozen standalone single-shot decoding settings:
- Native Halo vLLM 0.32.0 (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0)
- Single vllm serve launch per arm covering all 590 prompts x 3 inference seeds (1,770 completions/arm)
- temperature=1.0, top_p=0.95, top_k=64, max_tokens=6144, max_model_len=16384, max_num_batched_tokens=16384
- Strict boxed SymPy grading (require_locked_math_grader) + relaxed unboxed diagnostic + full completion preservation
- Zero test-time cloud LLM calls, zero tools, zero writes inside the repository tree

Safety gates:
- Refuses any sealed dataset load or download without explicit ``--sealed-ok``.
- ``--dry-run`` / ``--plan-hf-jobs`` never touch sealed files, never invoke GPUs, and reconcile exact
  costs/timeouts against the $16.00 HF final-validation reserve before execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import reproduce_eval as repro  # noqa: E402
import unboxed_answer_audit as unboxed_audit  # noqa: E402
from evaluation.parsing import (  # noqa: E402
    answers_match,
    extract_boxed_answer,
    parse_gemma4_thinking,
    require_locked_math_grader,
)
from evaluation.prompting import math_messages  # noqa: E402

SERVING_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
RTX_PRO_6000_USD_PER_HOUR = 2.75
HF_FINAL_VAL_RESERVE_USD = 16.00
MODAL_FINAL_VAL_RESERVE_USD = 9.00

FROZEN_DECODING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "max_tokens": 6144,
    "max_model_len": 16384,
    "max_num_batched_tokens": 16384,
    "dtype": "bfloat16",
    "enable_prefix_caching": True,
    "enable_thinking": True,
    "seeds": [0, 1, 2],
}

PRIMARY_FOUR_ARMS: tuple[str, ...] = ("h3_qat_4", "stock_bf16", "google_w4_qat", "trained_w4_4")
STOCK_BF16_SAFETENSORS_SHA256 = "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503"
STOCK_BF16_SAFETENSORS_BYTES = 15992595884

# Pinned model arms (immutable standalone checkpoints; zero weight changes allowed).
@dataclass(frozen=True)
class SealedModelArm:
    arm_id: str
    display_name: str
    source_kind: str  # "hf_hub" | "bucket_master_repack" | "stock_ephemeral_repack"
    repo_id: str
    revision: Optional[str]
    expected_safetensors_sha256: Optional[str]
    expected_safetensors_bytes: Optional[int]
    expected_served_decoder_sha256: Optional[str]
    bucket_master_subpath: Optional[str]
    expected_master_sha256: Optional[str]
    repack_config: Optional[str]
    measured_cold_startup_min: float
    expected_tok_per_s: float
    conservative_tok_per_s: float
    expected_mean_tok: float
    conservative_mean_tok: float
    timeout_minutes: int
    execution_order: int


SEALED_MODEL_ARMS: dict[str, SealedModelArm] = {
    "h3_qat_4": SealedModelArm(
        arm_id="h3_qat_4",
        display_name="H3-QAT-4 (Frozen Standalone Flagship)",
        source_kind="hf_hub",
        repo_id="johannn05/edgethink-h3-qat-4-fallback",
        revision="efeda5974ca1189180f07943d4ba3b6d3d1e69eb",
        expected_safetensors_sha256="83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3",
        expected_safetensors_bytes=5914469108,
        expected_served_decoder_sha256="441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe",
        bucket_master_subpath=None,
        expected_master_sha256="c109dac12f1c4f587287b9bad03594c80b38696b317ac5ca134e9e79e139bc34",
        repack_config=None,
        measured_cold_startup_min=4.23,
        expected_tok_per_s=2300.0,
        conservative_tok_per_s=1912.0,
        expected_mean_tok=2600.0,
        conservative_mean_tok=3676.0,
        timeout_minutes=75,
        execution_order=1,
    ),
    "stock_bf16": SealedModelArm(
        arm_id="stock_bf16",
        display_name="Stock BF16 (google/gemma-4-E4B-it)",
        source_kind="hf_hub",
        repo_id="google/gemma-4-E4B-it",
        revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        expected_safetensors_sha256="cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503",
        expected_safetensors_bytes=15992595884,
        expected_served_decoder_sha256=None,
        bucket_master_subpath=None,
        expected_master_sha256=None,
        repack_config=None,
        measured_cold_startup_min=4.02,
        expected_tok_per_s=1400.0,
        conservative_tok_per_s=1236.0,
        expected_mean_tok=2500.0,
        conservative_mean_tok=3435.0,
        timeout_minutes=95,
        execution_order=2,
    ),
    "google_w4_qat": SealedModelArm(
        arm_id="google_w4_qat",
        display_name="Google Official W4 QAT (W4A16 Marlin)",
        source_kind="hf_hub",
        repo_id="google/gemma-4-E4B-it-qat-w4a16-ct",
        revision="6cd26aaa2357fb2bad8c51699a7558a4d1a965bb",
        expected_safetensors_sha256="19d89d2a4b3e401a3eae75ec08ab112810421a036c91d8c8226b686be7fe0c5d",
        expected_safetensors_bytes=11513861828,
        expected_served_decoder_sha256=None,
        bucket_master_subpath=None,
        expected_master_sha256=None,
        repack_config=None,
        measured_cold_startup_min=3.96,
        expected_tok_per_s=1900.0,
        conservative_tok_per_s=1665.0,
        expected_mean_tok=2800.0,
        conservative_mean_tok=3892.0,
        timeout_minutes=85,
        execution_order=3,
    ),
    "trained_w4_4": SealedModelArm(
        arm_id="trained_w4_4",
        display_name="Trained W4-4 (conv_w4_marlin_ple_int4)",
        source_kind="bucket_master_repack",
        repo_id="google/gemma-4-E4B-it",
        revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        expected_safetensors_sha256="370075de98553c2ea266d3f24be615dfdbac8743d3db9c1331532e917b3c5559",
        expected_safetensors_bytes=6095091300,
        expected_served_decoder_sha256="ef0cd7f83ebb8d39079aeac6f13f9ac845f2c4df0b630a5735b5a9044a5256ad",
        bucket_master_subpath="conv_w4_23/train/decoder_master.safetensors",
        expected_master_sha256="acb4226fb2416cbc4b5748367d495876765b3a37fb28c3cda50af6d7b18c9b55",
        repack_config="conv_w4_marlin_ple_int4",
        measured_cold_startup_min=5.10,  # ~4.10m boot+load + ~1.0m ephemeral local-disk overlay+repack
        expected_tok_per_s=2200.0,
        conservative_tok_per_s=1850.0,
        expected_mean_tok=2600.0,
        conservative_mean_tok=3600.0,
        timeout_minutes=75,
        execution_order=4,
    ),
    "stock_w4_4": SealedModelArm(
        arm_id="stock_w4_4",
        display_name="Untrained Stock W4-4 (stock_w4_marlin_ple_int4)",
        source_kind="stock_ephemeral_repack",
        repo_id="google/gemma-4-E4B-it",
        revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        expected_safetensors_sha256=None,
        expected_safetensors_bytes=None,
        expected_served_decoder_sha256="d4e935b2096b90a676990262f49f1616a8b71e2e6621fed0ce6d04d4f6997086",
        bucket_master_subpath=None,
        expected_master_sha256=None,
        repack_config="stock_w4_marlin_ple_int4",
        measured_cold_startup_min=4.80,  # ~1.2m stock download + ~0.65m ephemeral pack + ~3.0m vLLM boot
        expected_tok_per_s=2200.0,
        conservative_tok_per_s=1850.0,
        expected_mean_tok=2600.0,
        conservative_mean_tok=3586.0,
        timeout_minutes=24,
        execution_order=5,
    ),
}

SEALED_SUITES: dict[str, dict[str, Any]] = {
    "math500": {
        "suite": "math500",
        "n_items": 500,
        "repo_id": "HuggingFaceH4/MATH-500",
        "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "hub_filename": "test.jsonl",
        "hub_split": "test",
        "local_filename": "math500.jsonl",
        "expected_sha256": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
    },
    "aime_2024": {
        "suite": "aime_2024",
        "n_items": 30,
        "repo_id": "HuggingFaceH4/aime_2024",
        "revision": "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
        "hub_filename": "data/train-00000-of-00001.parquet",
        "hub_split": "train",
        "local_filename": "aime_2024.jsonl",
        "expected_sha256": "26139847601a5037c237d5928b195e7260ca8074cf4f264b794af42847f79ccf",
    },
    "aime_2025": {
        "suite": "aime_2025",
        "n_items": 30,
        "repo_id": "MathArena/aime_2025",
        "revision": "c94da77eb22bbd6439e62a323bec18493a421302",
        "hub_filename": "data/train-00000-of-00001.parquet",
        "hub_split": "train",
        "local_filename": "aime_2025.jsonl",
        "expected_sha256": "9f9066ff48ad2e31f9bf1b1ac6d5e80693195f987985f2859f89dd25ffa51c2d",
    },
    "aime_2026": {
        "suite": "aime_2026",
        "n_items": 30,
        "repo_id": "MathArena/aime_2026",
        "revision": "d61f486805306e6e6b5913504c07763a99e1b112",
        "hub_filename": "data/train-00000-of-00001.parquet",
        "hub_split": "train",
        "local_filename": "aime_2026.jsonl",
        "expected_sha256": "ae72853349a46c5f08666feb42db2d09fb4ac4fd4768c726b29702df21c7768e",
    },
}

EXPECTED_PROMPT_SET_SHA256: dict[str, str] = {
    "math500": "d7bd0d3f0b4b75e375ab8f9693d46375bc8bf7a88c328fcfb63fef4967c87e94",
    "aime_2024_2026": "c7f1f59d7802cf1206d90451d5f0907e633c544fa2bb9ffde0f981f998638f76",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint_digest(checkpoint_dir: Path, arm: SealedModelArm) -> dict[str, Any]:
    """Verify serialized model.safetensors byte size and SHA-256 before serving."""
    st_path = checkpoint_dir / "model.safetensors"
    result: dict[str, Any] = {"arm_id": arm.arm_id, "checkpoint_dir": str(checkpoint_dir)}
    if arm.expected_safetensors_sha256 is None:
        result["verified"] = True
        result["note"] = "revision-pinned upstream sharded or hub repo"
        return result
    if not st_path.is_file():
        raise FileNotFoundError(f"{arm.arm_id}: expected {st_path} not found")
    size = st_path.stat().st_size
    if arm.expected_safetensors_bytes is not None and size != arm.expected_safetensors_bytes:
        raise ValueError(
            f"{arm.arm_id}: model.safetensors size {size} != expected {arm.expected_safetensors_bytes}"
        )
    digest = sha256_file(st_path)
    if digest != arm.expected_safetensors_sha256:
        raise ValueError(
            f"{arm.arm_id}: model.safetensors SHA-256 {digest} != expected {arm.expected_safetensors_sha256}"
        )
    result["model_safetensors_bytes"] = size
    result["model_safetensors_sha256"] = digest
    result["verified"] = True
    return result


def reconcile_sealed_eval_budget(
    arms: Sequence[str],
    *,
    n_prompts: int = 590,
    n_seeds: int = 3,
    reserve_usd: float = HF_FINAL_VAL_RESERVE_USD,
    usd_per_hour: float = RTX_PRO_6000_USD_PER_HOUR,
) -> dict[str, Any]:
    """Reconcile expected runtime/cost and hard timeout caps against the HF final-validation reserve."""
    total_prompts_per_arm = int(n_prompts) * int(n_seeds)
    per_arm: list[dict[str, Any]] = []
    expected_sum = 0.0
    conservative_sum = 0.0
    cap_sum = 0.0
    primary_three_cap = 0.0

    for arm_id in arms:
        arm = SEALED_MODEL_ARMS[arm_id]
        exp_gen_min = (total_prompts_per_arm * arm.expected_mean_tok) / arm.expected_tok_per_s / 60.0
        cons_gen_min = (total_prompts_per_arm * arm.conservative_mean_tok) / arm.conservative_tok_per_s / 60.0
        exp_min = arm.measured_cold_startup_min + exp_gen_min
        cons_min = arm.measured_cold_startup_min + cons_gen_min
        exp_usd = exp_min / 60.0 * usd_per_hour
        cons_usd = cons_min / 60.0 * usd_per_hour
        cap_usd = arm.timeout_minutes / 60.0 * usd_per_hour
        expected_sum += exp_usd
        conservative_sum += cons_usd
        cap_sum += cap_usd
        if arm_id in ("h3_qat_4", "stock_bf16", "google_w4_qat"):
            primary_three_cap += cap_usd
        timeout_margin_min = arm.timeout_minutes - cons_min
        per_arm.append(
            {
                "arm_id": arm_id,
                "display_name": arm.display_name,
                "source_kind": arm.source_kind,
                "prompts_x_seeds": total_prompts_per_arm,
                "expected_minutes": round(exp_min, 2),
                "conservative_minutes": round(cons_min, 2),
                "timeout_minutes": arm.timeout_minutes,
                "timeout_margin_vs_conservative_min": round(timeout_margin_min, 2),
                "expected_usd": round(exp_usd, 2),
                "conservative_usd": round(cons_usd, 2),
                "cap_usd": round(cap_usd, 2),
                "timeout_covers_conservative": timeout_margin_min >= 5.0,
            }
        )

    shortfall_cap = max(0.0, round(cap_sum - reserve_usd, 2))
    headroom_cap = round(reserve_usd - cap_sum, 2)
    headroom_expected = round(reserve_usd - expected_sum, 2)
    warnings: list[str] = []
    if cap_sum > reserve_usd:
        warnings.append(
            f"SHORTFALL: 4-arm hard cap sum (${cap_sum:.2f}) exceeds HF final-val reserve (${reserve_usd:.2f}) "
            f"by ${shortfall_cap:.2f}."
        )
    elif headroom_cap < 1.50:
        warnings.append(
            f"TIGHT_RETRY_MARGIN: 4-arm hard cap sum (${cap_sum:.2f}) fits inside ${reserve_usd:.2f} reserve "
            f"(headroom ${headroom_cap:.2f}), leaving <$1.50 for a full job retry. Run arms sequentially in "
            "execution_order (h3_qat_4 -> stock_bf16 -> google_w4_qat, 3-arm cap "
            f"${primary_three_cap:.2f}); verify settled balance >= $3.44 before launching trained_w4_4 "
            "or route trained_w4_4 to the untouched $9.00 Modal final-val reserve."
        )
    for row in per_arm:
        if not row["timeout_covers_conservative"]:
            warnings.append(
                f"TIGHT_TIMEOUT: {row['arm_id']} timeout {row['timeout_minutes']}m leaves only "
                f"{row['timeout_margin_vs_conservative_min']}m over conservative estimate {row['conservative_minutes']}m."
            )

    return {
        "hardware": "HF RTX PRO 6000 (96 GB)",
        "usd_per_hour": usd_per_hour,
        "reserve_usd": reserve_usd,
        "n_prompts": n_prompts,
        "n_seeds": n_seeds,
        "total_completions_per_arm": total_prompts_per_arm,
        "per_arm": per_arm,
        "expected_total_usd": round(expected_sum, 2),
        "conservative_total_usd": round(conservative_sum, 2),
        "cap_total_usd": round(cap_sum, 2),
        "primary_three_cap_usd": round(primary_three_cap, 2),
        "headroom_vs_expected_usd": headroom_expected,
        "headroom_vs_cap_usd": headroom_cap,
        "cap_fits_reserve": cap_sum <= reserve_usd,
        "shortfall_usd": shortfall_cap,
        "warnings": warnings,
    }


def _prompt_set_sha256(prompts: Sequence[str]) -> str:
    """Order-independent SHA-256 over a prompt set (matching manifests/dataset_splits_sha256.json)."""
    digests = sorted(hashlib.sha256(p.encode("utf-8")).hexdigest() for p in prompts)
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()


def _read_parquet_rows(fp: Path, *, repo_id: str, split: str) -> list[dict[str, Any]]:
    """Read a hash-verified parquet file via pyarrow/pandas/datasets or stdlib HF Datasets Server fallback."""
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415

        return list(pq.read_table(fp).to_pylist())
    except ImportError:
        pass
    try:
        import pandas as pd  # noqa: PLC0415

        return list(pd.read_parquet(fp).to_dict(orient="records"))
    except ImportError:
        pass
    try:
        from datasets import load_dataset  # noqa: PLC0415

        ds = load_dataset("parquet", data_files=str(fp), split="train")
        return [dict(r) for r in ds]
    except ImportError:
        pass

    # Pure-stdlib fallback if container has no parquet library; caller still enforces exact prompt_set_sha256!
    qs = urllib.parse.urlencode({"dataset": repo_id, "config": "default", "split": split, "offset": 0, "length": 100})
    url = f"https://datasets-server.huggingface.co/rows?{qs}"
    with urllib.request.urlopen(url, timeout=60.0) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [dict(entry["row"]) for entry in (payload.get("rows") or [])]


def _normalize_row(suite_name: str, row: Mapping[str, Any], index: int) -> dict[str, Any]:
    raw_problem = str(row.get("problem") or row.get("question") or row.get("prompt") or "")
    problem = raw_problem.strip()
    answer = row.get("answer") if "answer" in row else row.get("gold")
    if not problem or answer is None:
        raise ValueError(f"{suite_name}[{index}] missing required problem/answer fields")
    raw_id = row.get("unique_id")
    if raw_id is None:
        raw_id = row.get("problem_idx")
    if raw_id is None:
        raw_id = row.get("id")
    if raw_id is None:
        raw_id = str(index)
    return {
        "id": f"{suite_name}:{raw_id}",
        "suite": suite_name,
        "problem": problem,
        "_raw_problem": raw_problem,
        "answer": str(answer).strip(),
    }


def resolve_local_sealed_file(
    local_sealed_dir: Path,
    suite_name: str,
    spec: Mapping[str, Any],
) -> tuple[Path, str]:
    """Resolve a local sealed suite file across flat and nested ``build_dataset_splits.py`` layouts.

    Checks, in deterministic order:
    1. ``<dir>/<local_filename>`` (legacy flat JSONL, e.g. ``math500.jsonl``)
    2. ``<dir>/<suite_name>/<hub_filename>`` (e.g. ``reference/datasets/math500/test.jsonl``)
    3. ``<dir>/datasets/<suite_name>/<hub_filename>`` (e.g. ``reference/datasets/math500/test.jsonl`` when ``--local-sealed-dir reference``)
    4. ``<dir>/datasets/<local_filename>`` (flat JSONL under ``datasets/``)
    """
    local_name = str(spec["local_filename"])
    hub_file = str(spec["hub_filename"])
    candidates = (
        (local_sealed_dir / local_name, local_name),
        (local_sealed_dir / suite_name / hub_file, f"{suite_name}/{hub_file}"),
        (local_sealed_dir / "datasets" / suite_name / hub_file, f"datasets/{suite_name}/{hub_file}"),
        (local_sealed_dir / "datasets" / local_name, f"datasets/{local_name}"),
    )
    for fp, rel_display in candidates:
        if fp.is_file():
            return fp, rel_display
    tried = ", ".join(rel for _, rel in candidates)
    raise FileNotFoundError(
        f"missing local sealed suite file for {suite_name!r} under {local_sealed_dir.name!r} (tried: {tried})"
    )


def load_sealed_suites(
    *,
    sealed_ok: bool,
    suites: Sequence[str] = ("math500", "aime_2024", "aime_2025", "aime_2026"),
    local_sealed_dir: Optional[Path] = None,
    download_hub: bool = False,
    verify_hashes: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load owner-operated sealed MATH-500 and AIME 2024-2026 items with exact SHA-256 verification.

    Refuses to run unless ``sealed_ok=True``. Never called in ``--dry-run`` and NEVER logs prompt/answer text.
    """
    if not sealed_ok:
        raise RuntimeError(
            "REFUSED: sealed MATH-500 / AIME 2024-2026 loading requires explicit --sealed-ok "
            "(owner-operated sealed evaluation only)."
        )

    items: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {}
    for suite_name in suites:
        if suite_name not in SEALED_SUITES:
            raise ValueError(f"unknown sealed suite {suite_name!r}; expected one of {sorted(SEALED_SUITES)}")
        spec = SEALED_SUITES[suite_name]
        rows: list[dict[str, Any]]
        actual_sha: Optional[str] = None
        source_desc: str

        if local_sealed_dir is not None:
            fp, rel_display = resolve_local_sealed_file(local_sealed_dir, suite_name, spec)
            actual_sha = sha256_file(fp)
            if verify_hashes and spec.get("expected_sha256") and actual_sha != spec["expected_sha256"]:
                raise ValueError(
                    f"{suite_name}: SHA-256 mismatch {actual_sha} != expected {spec['expected_sha256']}"
                )
            if fp.suffix.lower() == ".jsonl":
                rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            elif fp.suffix.lower() == ".parquet":
                rows = _read_parquet_rows(fp, repo_id=str(spec["repo_id"]), split=str(spec.get("hub_split", "train")))
            else:
                raise ValueError(f"unsupported local sealed filename: {fp.name}")
            source_desc = f"local://{rel_display}"
        elif download_hub:
            from huggingface_hub import hf_hub_download  # noqa: PLC0415

            hub_file = str(spec["hub_filename"])
            fp = Path(
                hf_hub_download(
                    repo_id=spec["repo_id"],
                    filename=hub_file,
                    repo_type="dataset",
                    revision=spec["revision"],
                    token=False,
                )
            )
            actual_sha = sha256_file(fp)
            if verify_hashes and spec.get("expected_sha256") and actual_sha != spec["expected_sha256"]:
                raise ValueError(
                    f"{suite_name}: Hub file SHA-256 mismatch {actual_sha} != expected {spec['expected_sha256']}"
                )
            if hub_file.endswith(".jsonl"):
                rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            elif hub_file.endswith(".parquet"):
                rows = _read_parquet_rows(fp, repo_id=str(spec["repo_id"]), split=str(spec.get("hub_split", "train")))
            else:
                raise ValueError(f"unsupported sealed hub filename: {hub_file}")
            source_desc = f"hf://{spec['repo_id']}@{spec['revision']}/{hub_file}"
        else:
            raise ValueError("provide either --local-sealed-dir or --download-hub with --sealed-ok")

        if len(rows) != int(spec["n_items"]):
            raise ValueError(f"{suite_name}: loaded {len(rows)} rows, expected {spec['n_items']}")
        normed = [_normalize_row(suite_name, r, i) for i, r in enumerate(rows)]
        items.extend(normed)
        manifest[suite_name] = {
            "n_items": len(normed),
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "source": source_desc,
            "sha256": actual_sha,
            "expected_sha256": spec.get("expected_sha256"),
            "sha256_verified": bool(actual_sha and actual_sha == spec.get("expected_sha256")),
        }

    # Verify order-independent prompt_set_sha256 against manifests/dataset_splits_sha256.json!
    # Matches build_dataset_splits.py:143 which hashes raw str(row["problem"]) before .strip().
    if verify_hashes:
        suite_set = set(suites)
        if "math500" in suite_set:
            got_m5 = _prompt_set_sha256([it.get("_raw_problem", it["problem"]) for it in items if it["suite"] == "math500"])
            if got_m5 != EXPECTED_PROMPT_SET_SHA256["math500"]:
                raise ValueError(f"MATH-500 prompt_set_sha256 mismatch: {got_m5} != {EXPECTED_PROMPT_SET_SHA256['math500']}")
            manifest["math500"]["prompt_set_sha256_verified"] = True
        if {"aime_2024", "aime_2025", "aime_2026"}.issubset(suite_set):
            got_ai = _prompt_set_sha256([it.get("_raw_problem", it["problem"]) for it in items if it["suite"].startswith("aime_")])
            if got_ai != EXPECTED_PROMPT_SET_SHA256["aime_2024_2026"]:
                raise ValueError(
                    f"AIME-2024-2026 prompt_set_sha256 mismatch: {got_ai} != {EXPECTED_PROMPT_SET_SHA256['aime_2024_2026']}"
                )
            manifest["aime_2024_2026_prompt_set_sha256_verified"] = True

    return items, manifest


def stage_w4_4_packed_checkpoint(
    *,
    bucket_mount: Path,
    work_dir: Path,
    arm: SealedModelArm = SEALED_MODEL_ARMS["trained_w4_4"],
    overlay_fn: Optional[Callable[[Path, Path], tuple[Path, dict[str, Any]]]] = None,
    run_fn: Callable[..., Any] = subprocess.run,
) -> Path:
    """Deterministically materialize & hash-verify W4-4 (conv_w4_marlin_ple_int4) from bucket decoder master."""
    if arm.bucket_master_subpath is None or arm.repack_config is None:
        raise ValueError(f"{arm.arm_id} is not a bucket_master_repack arm")
    master_src = bucket_mount / arm.bucket_master_subpath
    if not master_src.is_file():
        raise FileNotFoundError(f"W4-4 continuous decoder master not found at {master_src}")
    master_sha = sha256_file(master_src)
    if arm.expected_master_sha256 and master_sha != arm.expected_master_sha256:
        raise ValueError(f"W4-4 master SHA-256 {master_sha} != expected {arm.expected_master_sha256}")

    train_dir = master_src.parent
    packed_dir = work_dir / "w4_4_packed"
    pack_json = work_dir / "w4_4_pack.json"
    if packed_dir.exists():
        shutil.rmtree(packed_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Overlay continuous decoder master onto pinned stock BF16 snapshot via conventional_w4_23.overlay_source(train_dir, work).
    if overlay_fn is None:
        import conventional_w4_23 as conv_w4  # noqa: PLC0415

        overlay_fn = conv_w4.overlay_source

    source_dir, _trained = overlay_fn(train_dir, work_dir)
    try:
        pack_cmd = [
            sys.executable,
            "-u",
            str(SCRIPTS_DIR / "deploy_bench_22f.py"),
            "pack",
            "--config",
            arm.repack_config,
            "--source",
            str(source_dir),
            "--out-dir",
            str(packed_dir),
            "--out",
            str(pack_json),
        ]
        run_fn(pack_cmd, check=True)
    finally:
        # Free ~32 GB temporary BF16 stock + overlay before starting vLLM
        shutil.rmtree(source_dir, ignore_errors=True)
        shutil.rmtree(work_dir / "stock", ignore_errors=True)

    if pack_json.is_file() and arm.expected_served_decoder_sha256:
        pack_meta = json.loads(pack_json.read_text(encoding="utf-8"))
        served_sha = pack_meta.get("served_decoder_linear_sha256")
        if served_sha and served_sha != arm.expected_served_decoder_sha256:
            raise ValueError(
                f"{arm.arm_id}: served_decoder_linear_sha256 {served_sha} != expected {arm.expected_served_decoder_sha256}"
            )
    verify_checkpoint_digest(packed_dir, arm)
    return packed_dir


def stage_stock_w4_4_packed_checkpoint(
    *,
    work_dir: Path,
    arm: SealedModelArm = SEALED_MODEL_ARMS["stock_w4_4"],
    download_fn: Optional[Callable[..., str]] = None,
    run_fn: Callable[..., Any] = subprocess.run,
) -> tuple[Path, dict[str, Any]]:
    """Deterministically materialize Untrained Stock W4 + INT4 PLE strictly in ephemeral /tmp.

    Reuses the exact #22F ``stock_w4_marlin_ple_int4`` symmetric W4 g=64 + INT4 PLE packer with
    zero new fitting/training, verifies both the pinned Stock BF16 input digest and the exact
    historical #22F ``served_decoder_linear_sha256``, and deletes the temporary BF16 snapshot
    before vLLM starts so zero weight bytes are ever uploaded to persistent HF storage.
    """
    if arm.source_kind != "stock_ephemeral_repack" or arm.repack_config is None:
        raise ValueError(f"{arm.arm_id} is not a stock_ephemeral_repack arm")
    stock_dir = work_dir / "stock"
    packed_dir = work_dir / "stock_w4_4_packed"
    pack_json = work_dir / "stock_w4_4_pack.json"
    if packed_dir.exists():
        shutil.rmtree(packed_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if download_fn is None:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        download_fn = snapshot_download

    try:
        stock_path = Path(
            download_fn(
                repo_id=arm.repo_id,
                revision=arm.revision,
                local_dir=str(stock_dir),
                token=False,
            )
        )
        stock_st = stock_path / "model.safetensors"
        if not stock_st.is_file():
            raise FileNotFoundError(f"stock_w4_4: expected Stock BF16 weights at {stock_st}")
        stock_size = stock_st.stat().st_size
        if stock_size != STOCK_BF16_SAFETENSORS_BYTES:
            raise ValueError(f"stock_w4_4: Stock BF16 size {stock_size} != expected {STOCK_BF16_SAFETENSORS_BYTES}")
        stock_sha = sha256_file(stock_st)
        if stock_sha != STOCK_BF16_SAFETENSORS_SHA256:
            raise ValueError(f"stock_w4_4: Stock BF16 SHA-256 {stock_sha} != expected {STOCK_BF16_SAFETENSORS_SHA256}")

        pack_cmd = [
            sys.executable,
            "-u",
            str(SCRIPTS_DIR / "deploy_bench_22f.py"),
            "pack",
            "--config",
            arm.repack_config,
            "--source",
            str(stock_path),
            "--out-dir",
            str(packed_dir),
            "--out",
            str(pack_json),
        ]
        run_fn(pack_cmd, check=True)
    finally:
        # Free ~16 GB ephemeral Stock BF16 snapshot before starting vLLM
        shutil.rmtree(stock_dir, ignore_errors=True)

    if not pack_json.is_file():
        raise FileNotFoundError(f"stock_w4_4: packer did not produce {pack_json}")
    pack_meta = json.loads(pack_json.read_text(encoding="utf-8"))
    served_sha = pack_meta.get("served_decoder_linear_sha256")
    if arm.expected_served_decoder_sha256 and served_sha != arm.expected_served_decoder_sha256:
        raise ValueError(
            f"{arm.arm_id}: served_decoder_linear_sha256 {served_sha} != expected {arm.expected_served_decoder_sha256}"
        )
    if not (pack_meta.get("key_audit") or {}).get("passed", False):
        raise ValueError(f"{arm.arm_id}: pack key_audit did not pass")
    packed_st = packed_dir / "model.safetensors"
    if not packed_st.is_file():
        raise FileNotFoundError(f"{arm.arm_id}: expected packed weights at {packed_st}")
    pack_meta["packed_model_safetensors_bytes"] = packed_st.stat().st_size
    pack_meta["packed_model_safetensors_sha256"] = sha256_file(packed_st)
    pack_meta["source_stock_bf16_sha256"] = STOCK_BF16_SAFETENSORS_SHA256
    return packed_dir, pack_meta


def inspect_vllm_log_kernels(log_path: Path) -> dict[str, Any]:
    """Extract sanitized quantization/kernel/memory startup facts from a vLLM log (never prompt text)."""
    if not log_path.is_file():
        return {"log_present": False}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    kernels_seen: list[str] = []
    for kname in ("MarlinLinearKernel", "HummingLinearKernel", "CompressedTensorsEmbeddingWNA16Int", "compressed-tensors"):
        if kname in text:
            kernels_seen.append(kname)
    mem_lines = [
        ln.strip()
        for ln in lines
        if any(
            tok in ln
            for tok in (
                "Model loading took",
                "Available KV cache memory",
                "GPU KV cache size",
                "Using MarlinLinearKernel",
                "Using HummingLinearKernel",
                "CompressedTensorsEmbedding",
                "init engine",
            )
        )
    ][:25]
    return {
        "log_present": True,
        "kernels_seen": kernels_seen,
        "startup_telemetry_lines": mem_lines,
    }


def grade_math_strict_and_relaxed(raw_text: str, gold: str) -> dict[str, Any]:
    """Grade one Gemma-4 raw completion with locked SymPy strict/relaxed + separately labeled safe-numeric sensitivity."""
    parsed = parse_gemma4_thinking(raw_text)
    boxed = extract_boxed_answer(parsed.answer_text) if parsed.compliant and parsed.answer_text else None
    valid_format = boxed is not None
    strict_ok = bool(valid_format and answers_match(boxed, gold))
    relaxed_hit = boxed if strict_ok else unboxed_audit.relaxed_match(raw_text, gold)
    relaxed_ok = bool(strict_ok or relaxed_hit is not None)
    sn_strict = bool(strict_ok or (valid_format and repro.safe_numeric_answers_match(boxed, gold)))
    sn_relaxed = bool(
        relaxed_ok
        or sn_strict
        or (relaxed_hit is not None and repro.safe_numeric_answers_match(relaxed_hit, gold))
    )
    return {
        "strict_correct": strict_ok,
        "relaxed_correct": relaxed_ok,
        "safe_numeric_sensitivity_strict": sn_strict,
        "safe_numeric_sensitivity_relaxed": sn_relaxed,
        "safe_numeric_sensitivity_rescued_strict": bool(sn_strict and not strict_ok),
        "safe_numeric_sensitivity_rescued_relaxed": bool(sn_relaxed and not relaxed_ok),
        "valid_format": valid_format,
        "mode_compliant": bool(parsed.compliant),
        "strict_extracted": boxed,
        "relaxed_extracted": relaxed_hit,
    }


def _http_post_json(url: str, body: Mapping[str, Any], timeout: float = 900.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def render_math_prompt_text(problem: str, tokenizer: Optional[Any] = None) -> str:
    messages = math_messages(problem)
    if tokenizer is not None:
        return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True))
    return messages[0]["content"]


def run_arm_against_vllm(
    *,
    arm: SealedModelArm,
    base_url: str,
    served_model_name: str,
    items: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    max_tokens: int = 6144,
    concurrency: int = 64,
    endpoint_mode: str = "completions",
    tokenizer: Optional[Any] = None,
    post_fn: Callable[[str, Mapping[str, Any]], dict[str, Any]] = _http_post_json,
    progress_every: int = 100,
    blind_only: bool = False,
) -> list[dict[str, Any]]:
    """Run all (seed, problem) pairs against a running native vLLM server and optionally grade strict + relaxed.

    When ``blind_only=True``, gold answers are never accessed and no grading is performed (for agent-run
    generation whose completions are subsequently scored locally by the owner).
    Strictly sanitized: NEVER echoes sealed prompts, gold answers, or completion text to stdout/stderr.
    """
    if not blind_only:
        require_locked_math_grader()
    url = (
        f"{base_url.rstrip('/')}/v1/completions"
        if endpoint_mode == "completions"
        else f"{base_url.rstrip('/')}/v1/chat/completions"
    )
    work_items = [(seed, idx, item) for seed in seeds for idx, item in enumerate(items)]
    total_work = len(work_items)
    prog_lock = threading.Lock()
    prog_state = {"done": 0, "tokens": 0, "errors": 0, "t0": time.monotonic()}

    def _run_one(entry: tuple[int, int, Mapping[str, Any]]) -> dict[str, Any]:
        seed, idx, item = entry
        req_seed = int(seed) * 1_000_003 + idx
        t0 = time.monotonic()
        try:
            if endpoint_mode == "completions":
                prompt_str = render_math_prompt_text(str(item["problem"]), tokenizer=tokenizer)
                eff_max_tok = int(max_tokens)
                if tokenizer is not None:
                    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
                    room = int(FROZEN_DECODING["max_model_len"]) - len(p_ids) - 16
                    eff_max_tok = max(1, min(eff_max_tok, room))
                payload: dict[str, Any] = {
                    "model": served_model_name,
                    "prompt": prompt_str,
                    "max_tokens": eff_max_tok,
                    "temperature": FROZEN_DECODING["temperature"],
                    "top_p": FROZEN_DECODING["top_p"],
                    "top_k": FROZEN_DECODING["top_k"],
                    "seed": req_seed,
                    "skip_special_tokens": False,
                    "add_special_tokens": False,
                }
                resp = post_fn(url, payload)
                choice = resp["choices"][0]
                raw_text = str(choice.get("text") or "")
            else:
                payload = {
                    "model": served_model_name,
                    "messages": math_messages(str(item["problem"])),
                    "max_tokens": int(max_tokens),
                    "temperature": FROZEN_DECODING["temperature"],
                    "top_p": FROZEN_DECODING["top_p"],
                    "top_k": FROZEN_DECODING["top_k"],
                    "seed": req_seed,
                    "chat_template_kwargs": {"enable_thinking": True},
                }
                resp = post_fn(url, payload)
                choice = resp["choices"][0]
                msg = choice.get("message") or {}
                reasoning = str(msg.get("reasoning") or msg.get("reasoning_content") or "")
                content = str(msg.get("content") or "")
                raw_text = f"<|channel>thought\n{reasoning}<channel|>{content}" if reasoning else content

            elapsed = round(time.monotonic() - t0, 3)
            usage = resp.get("usage") or {}
            comp_tokens = int(usage.get("completion_tokens") or 0)
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            finish_reason = choice.get("finish_reason")
            rec: dict[str, Any] = {
                "id": str(item["id"]),
                "suite": str(item["suite"]),
                "arm_id": arm.arm_id,
                "seed": int(seed),
                "request_seed": req_seed,
                "text": raw_text,
                "prompt_tokens": prompt_tokens,
                "num_tokens": comp_tokens,
                "finish_reason": finish_reason,
                "truncated": finish_reason == "length",
                "wall_seconds": elapsed,
            }
            if not blind_only:
                rec.update(grade_math_strict_and_relaxed(raw_text, str(item["answer"])))
        except Exception as exc:  # noqa: BLE001 — sanitized: never leak prompt/answer/text!
            elapsed = round(time.monotonic() - t0, 3)
            comp_tokens = 0
            rec = {
                "id": str(item["id"]),
                "suite": str(item["suite"]),
                "arm_id": arm.arm_id,
                "seed": int(seed),
                "request_seed": req_seed,
                "text": "",
                "prompt_tokens": 0,
                "num_tokens": 0,
                "finish_reason": "request_error",
                "truncated": False,
                "wall_seconds": elapsed,
                "request_error_type": type(exc).__name__,
            }
            if not blind_only:
                rec.update(
                    {
                        "strict_correct": False,
                        "relaxed_correct": False,
                        "valid_format": False,
                        "mode_compliant": False,
                        "strict_extracted": None,
                        "relaxed_extracted": None,
                    }
                )
            with prog_lock:
                prog_state["errors"] += 1

        with prog_lock:
            prog_state["done"] += 1
            prog_state["tokens"] += comp_tokens
            d = prog_state["done"]
            if progress_every > 0 and (d % progress_every == 0 or d == total_work):
                dt = max(time.monotonic() - prog_state["t0"], 1e-3)
                print(
                    f"[sealed_eval] arm={arm.arm_id} done={d}/{total_work} "
                    f"tok={prog_state['tokens']:,} tok_s={prog_state['tokens']/dt:,.0f} "
                    f"errors={prog_state['errors']}",
                    flush=True,
                )
        return rec

    ordered: list[Optional[dict[str, Any]]] = [None] * total_work
    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futs = {pool.submit(_run_one, entry): pos for pos, entry in enumerate(work_items)}
        for fut in as_completed(futs):
            ordered[futs[fut]] = fut.result()
    return [r for r in ordered if r is not None]


def format_bootstrap_p_value(
    *,
    p_value: float,
    resolution_step: float,
    below_resolution: bool,
    decimals: int = 4,
) -> str:
    """Format a bootstrap p-value strictly from its actual procedure resolution (never assuming a fixed floor)."""
    step = min(1.0, max(0.0, float(resolution_step)))
    if below_resolution and step > 0.0:
        # Pick enough decimals so the actual step bound is never rounded to 0
        eff_dec = max(decimals, min(6, len(f"{step:.6f}".rstrip("0").split(".")[-1])))
        return f"< {step:.{eff_dec}f}"
    return f"{min(1.0, max(0.0, float(p_value))):.{decimals}f}"


def paired_prompt_bootstrap(
    arm_rows: Sequence[Mapping[str, Any]],
    base_rows: Sequence[Mapping[str, Any]],
    metric_key: str = "strict_correct",
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired prompt-clustered bootstrap 95% CI and two-sided p-value with exact procedure resolution."""
    by_prompt_arm: dict[str, list[float]] = {}
    by_prompt_base: dict[str, list[float]] = {}
    for row in arm_rows:
        by_prompt_arm.setdefault(str(row["id"]), []).append(1.0 if row[metric_key] else 0.0)
    for row in base_rows:
        by_prompt_base.setdefault(str(row["id"]), []).append(1.0 if row[metric_key] else 0.0)
    common = sorted(set(by_prompt_arm) & set(by_prompt_base))
    if not common:
        raise ValueError("no overlapping prompt IDs between arm and baseline completions")
    diffs = [
        (sum(by_prompt_arm[pid]) / len(by_prompt_arm[pid])) - (sum(by_prompt_base[pid]) / len(by_prompt_base[pid]))
        for pid in common
    ]
    n = len(diffs)
    point = sum(diffs) / n
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        draws.append(total / n)
    draws.sort()
    ci_lo = draws[int(0.025 * (n_resamples - 1))]
    ci_hi = draws[int(0.975 * (n_resamples - 1))]
    ge_count = sum(1 for d in draws if d >= 0.0)
    le_count = sum(1 for d in draws if d <= 0.0)
    tail_count = min(ge_count, le_count)
    two_sided_factor = 2
    p_two = min(1.0, (two_sided_factor * tail_count) / n_resamples)
    p_step = min(1.0, two_sided_factor / n_resamples)
    p_plus_one = min(1.0, (two_sided_factor * (tail_count + 1)) / (n_resamples + 1))
    below_res = tail_count == 0
    return {
        "metric": metric_key,
        "n_prompts": n,
        "delta_pp": round(100.0 * point, 3),
        "ci_low_pp": round(100.0 * ci_lo, 3),
        "ci_high_pp": round(100.0 * ci_hi, 3),
        "p_two_sided": round(p_two, 5),
        "p_two_sided_plus_one": round(p_plus_one, 5),
        "tail_count": tail_count,
        "two_sided_factor": two_sided_factor,
        "p_resolution_step": round(p_step, 6),
        "p_below_resolution": below_res,
        "p_two_sided_display": format_bootstrap_p_value(
            p_value=p_two, resolution_step=p_step, below_resolution=below_res
        ),
        "p_procedure": "paired_prompt_bootstrap_two_sided_empirical_with_plus_one",
        "n_resamples": n_resamples,
    }


def summarize_sealed_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    baseline_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Summarize strict + relaxed accuracy, tokens/correct, format/truncation, and per-suite breakdown."""
    def _agg(subset: Sequence[Mapping[str, Any]], base_subset: Optional[Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {"n_completions": 0}
        seeds = sorted({int(r["seed"]) for r in subset})
        strict_n = sum(1 for r in subset if r["strict_correct"])
        relaxed_n = sum(1 for r in subset if r["relaxed_correct"])
        sn_strict_n = sum(1 for r in subset if r.get("safe_numeric_sensitivity_strict", r["strict_correct"]))
        sn_relaxed_n = sum(1 for r in subset if r.get("safe_numeric_sensitivity_relaxed", r["relaxed_correct"]))
        sn_strict_resc = sum(1 for r in subset if r.get("safe_numeric_sensitivity_rescued_strict"))
        sn_relaxed_resc = sum(1 for r in subset if r.get("safe_numeric_sensitivity_rescued_relaxed"))
        valid_n = sum(1 for r in subset if r["valid_format"])
        trunc_n = sum(1 for r in subset if r["truncated"])
        toks = sum(int(r["num_tokens"]) for r in subset)
        per_seed_strict = {
            s: round(sum(1 for r in subset if int(r["seed"]) == s and r["strict_correct"]) / max(1, sum(1 for r in subset if int(r["seed"]) == s)), 5)
            for s in seeds
        }
        per_seed_relaxed = {
            s: round(sum(1 for r in subset if int(r["seed"]) == s and r["relaxed_correct"]) / max(1, sum(1 for r in subset if int(r["seed"]) == s)), 5)
            for s in seeds
        }
        out: dict[str, Any] = {
            "n_completions": n,
            "n_prompts": len({str(r["id"]) for r in subset}),
            "seeds": seeds,
            "strict_correct": strict_n,
            "strict_accuracy": round(strict_n / n, 5),
            "strict_per_seed": per_seed_strict,
            "strict_seed_std": round(statistics.pstdev(per_seed_strict.values()), 5) if len(seeds) > 1 else 0.0,
            "relaxed_correct": relaxed_n,
            "relaxed_accuracy": round(relaxed_n / n, 5),
            "relaxed_per_seed": per_seed_relaxed,
            "safe_numeric_sensitivity": {
                "strict_correct": sn_strict_n,
                "strict_accuracy": round(sn_strict_n / n, 5),
                "relaxed_correct": sn_relaxed_n,
                "relaxed_accuracy": round(sn_relaxed_n / n, 5),
                "strict_rescued_count": sn_strict_resc,
                "relaxed_rescued_count": sn_relaxed_resc,
                "note": (
                    "Separately labeled zero-eval AST-allowlisted safe numeric sensitivity diagnostic; "
                    "original frozen SymPy strict/relaxed scores above remain primary and untouched."
                ),
            },
            "valid_format_rate": round(valid_n / n, 5),
            "truncation_rate": round(trunc_n / n, 5),
            "total_completion_tokens": toks,
            "mean_completion_tokens": round(toks / n, 2),
            "tokens_per_correct_strict": round(toks / strict_n, 2) if strict_n else None,
            "tokens_per_correct_relaxed": round(toks / relaxed_n, 2) if relaxed_n else None,
        }
        if base_subset:
            out["paired_bootstrap_strict_vs_baseline"] = paired_prompt_bootstrap(subset, base_subset, "strict_correct")
            out["paired_bootstrap_relaxed_vs_baseline"] = paired_prompt_bootstrap(subset, base_subset, "relaxed_correct")
        return out

    suites = sorted({str(r["suite"]) for r in rows})
    by_suite: dict[str, Any] = {}
    for s in suites:
        sub = [r for r in rows if r["suite"] == s]
        bsub = [r for r in baseline_rows if r["suite"] == s] if baseline_rows else None
        by_suite[s] = _agg(sub, bsub)

    aime_rows = [r for r in rows if str(r["suite"]).startswith("aime_")]
    if aime_rows:
        aime_base = [r for r in baseline_rows if str(r["suite"]).startswith("aime_")] if baseline_rows else None
        by_suite["aime_2024_2026_combined"] = _agg(aime_rows, aime_base)

    return {
        "overall_590": _agg(rows, baseline_rows),
        "by_suite": by_suite,
    }


def summarize_blind_operational(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize strictly operational (non-correctness) metrics for blind completions."""
    def _op(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {"n_completions": 0}
        seeds = sorted({int(r["seed"]) for r in subset})
        trunc_n = sum(1 for r in subset if r.get("truncated"))
        err_n = sum(1 for r in subset if r.get("request_error_type"))
        toks = sum(int(r.get("num_tokens") or 0) for r in subset)
        prompt_toks = sum(int(r.get("prompt_tokens") or 0) for r in subset)
        return {
            "n_completions": n,
            "n_prompts": len({str(r["id"]) for r in subset}),
            "seeds": seeds,
            "request_errors": err_n,
            "truncation_count": trunc_n,
            "truncation_rate": round(trunc_n / n, 5),
            "total_prompt_tokens": prompt_toks,
            "total_completion_tokens": toks,
            "mean_completion_tokens": round(toks / n, 2),
        }

    suites = sorted({str(r["suite"]) for r in rows})
    by_suite: dict[str, Any] = {s: _op([r for r in rows if r["suite"] == s]) for s in suites}
    aime_rows = [r for r in rows if str(r["suite"]).startswith("aime_")]
    if aime_rows:
        by_suite["aime_2024_2026_combined"] = _op(aime_rows)
    return {"overall_590": _op(rows), "by_suite": by_suite}


def score_blind_arm_dir(
    arm_dir: Path,
    *,
    sealed_ok: bool,
    local_sealed_dir: Optional[Path] = None,
    download_hub: bool = False,
) -> dict[str, Any]:
    """Owner-only local scorer for a blind arm directory (``completions_blind.jsonl`` -> ``completions.jsonl`` + ``summary.json``)."""
    require_locked_math_grader()
    resolved = repro.validate_out_dir(arm_dir)
    blind_path = resolved / "completions_blind.jsonl"
    op_path = resolved / "operational_summary.json"
    if not blind_path.is_file():
        raise FileNotFoundError(f"missing blind completions file: {blind_path}")
    op_meta = json.loads(op_path.read_text(encoding="utf-8")) if op_path.is_file() else {}
    actual_blind_sha = sha256_file(blind_path)
    recorded_blind_sha = op_meta.get("completions_blind_sha256")
    if recorded_blind_sha and recorded_blind_sha != actual_blind_sha:
        raise ValueError(f"completions_blind.jsonl SHA-256 mismatch ({actual_blind_sha} != {recorded_blind_sha})")

    items, suite_manifest = load_sealed_suites(
        sealed_ok=sealed_ok,
        local_sealed_dir=local_sealed_dir,
        download_hub=download_hub,
    )
    answer_by_id = {str(it["id"]): str(it["answer"]) for it in items}
    blind_rows = [json.loads(ln) for ln in blind_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not blind_rows:
        raise ValueError(f"no blind completion rows found in {blind_path}")

    seen_pairs: set[tuple[int, str]] = set()
    scored_rows: list[dict[str, Any]] = []
    for row in blind_rows:
        pid = str(row["id"])
        seed = int(row["seed"])
        if pid not in answer_by_id:
            raise ValueError(f"unknown item id {pid!r} in {blind_path}")
        if (seed, pid) in seen_pairs:
            raise ValueError(f"duplicate (seed={seed}, id={pid}) row in {blind_path}")
        seen_pairs.add((seed, pid))
        if row.get("request_error_type"):
            grade = {
                "strict_correct": False,
                "relaxed_correct": False,
                "valid_format": False,
                "mode_compliant": False,
                "strict_extracted": None,
                "relaxed_extracted": None,
            }
        else:
            grade = grade_math_strict_and_relaxed(str(row.get("text") or ""), answer_by_id[pid])
        scored_rows.append({**row, **grade})

    comp_path = resolved / "completions.jsonl"
    with open(comp_path, "w", encoding="utf-8", newline="\n") as fh:
        for row in scored_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    arm_id = str(op_meta.get("arm_id") or scored_rows[0].get("arm_id") or resolved.name)
    arm_summary = {
        "arm_id": arm_id,
        "display_name": op_meta.get("display_name") or (SEALED_MODEL_ARMS[arm_id].display_name if arm_id in SEALED_MODEL_ARMS else arm_id),
        "scored_from_blind_sha256": actual_blind_sha,
        "digest_verification": op_meta.get("digest_verification") or {},
        "startup_seconds": op_meta.get("startup_seconds"),
        "eval_seconds": op_meta.get("eval_seconds"),
        "request_errors": sum(1 for r in scored_rows if r.get("request_error_type")),
        "completions_file": comp_path.name,
        "completions_sha256": sha256_file(comp_path),
        "suite_manifest": suite_manifest,
        **summarize_sealed_rows(scored_rows),
    }
    (resolved / "summary.json").write_text(json.dumps(arm_summary, indent=2) + "\n", encoding="utf-8")
    return arm_summary


def holm_bonferroni_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down multiplicity adjustment preserving monotonicity."""
    if not p_values:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank_idx, (key, raw_p) in enumerate(ordered):
        mult = m - rank_idx
        val = min(1.0, max(running_max, float(raw_p) * mult))
        running_max = val
        adjusted[key] = round(val, 5)
    return adjusted


def holm_bonferroni_with_resolution(
    contrasts: Mapping[str, Mapping[str, Any]],
    *,
    p_key: str = "p_two_sided",
    step_key: str = "p_resolution_step",
    below_key: str = "p_below_resolution",
    plus_one_key: str = "p_two_sided_plus_one",
) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni adjustment while tracking exact procedure-derived resolution bounds.

    When raw bootstrap tail_count == 0 (``p_below_resolution == True``), step-down monotonicity
    applied to ``resolution_step`` yields the exact permutation-invariant Holm upper bound
    (e.g., ``< 0.0018`` for 9 contrasts at two-sided B=10,000 where step = 2/10,000 = 0.0002)
    rather than reporting ``0.00000`` or assuming an arbitrary minimum p-value.
    """
    if not contrasts:
        return {}
    raw_map = {k: float(v[p_key]) for k, v in contrasts.items()}
    adj_emp = holm_bonferroni_adjust(raw_map)
    bound_map = {
        k: (float(v[step_key]) if bool(v.get(below_key)) else float(v[p_key]))
        for k, v in contrasts.items()
    }
    adj_bound = holm_bonferroni_adjust(bound_map)
    plus_one_map = {
        k: float(v[plus_one_key]) if plus_one_key in v else bound_map[k]
        for k, v in contrasts.items()
    }
    adj_plus_one = holm_bonferroni_adjust(plus_one_map)

    out: dict[str, dict[str, Any]] = {}
    for k, v in contrasts.items():
        below = bool(v.get(below_key))
        p_h = adj_emp[k]
        p_h_bound = adj_bound[k]
        out[k] = {
            "p_holm": p_h,
            "p_holm_plus_one": adj_plus_one[k],
            "p_holm_resolution_bound": p_h_bound,
            "p_holm_below_resolution": below,
            "p_holm_display": format_bootstrap_p_value(
                p_value=p_h, resolution_step=p_h_bound, below_resolution=below
            ),
            "holm_family_size": len(contrasts),
        }
    return out


def _filter_suite_rows(rows: Sequence[Mapping[str, Any]], scope: str) -> list[Mapping[str, Any]]:
    if scope == "overall_590":
        return list(rows)
    if scope == "aime_2024_2026_combined":
        return [r for r in rows if str(r.get("suite", "")).startswith("aime_")]
    return [r for r in rows if str(r.get("suite", "")) == scope]


def _restrict_to_common_seeds(
    lhs_rows: Sequence[Mapping[str, Any]],
    rhs_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]], list[int]]:
    """Restrict paired comparisons strictly to seeds present in BOTH arms (never Seed-0 vs 3-seed average)."""
    lhs_seeds = {int(r["seed"]) for r in lhs_rows}
    rhs_seeds = {int(r["seed"]) for r in rhs_rows}
    common = sorted(lhs_seeds & rhs_seeds)
    if not common:
        raise ValueError(f"no overlapping seeds between arms ({sorted(lhs_seeds)} vs {sorted(rhs_seeds)})")
    common_set = set(common)
    return (
        [r for r in lhs_rows if int(r["seed"]) in common_set],
        [r for r in rhs_rows if int(r["seed"]) in common_set],
        common,
    )


def _format_submission_result_yaml(
    *,
    arm_summaries: Mapping[str, Mapping[str, Any]],
    flagship_arm: str = "h3_qat_4",
    baseline_arm: str = "stock_bf16",
) -> str:
    """Build exact paste-ready Section 3 ``result:`` YAML strictly from measured arm summaries."""
    flag = arm_summaries.get(flagship_arm)
    base = arm_summaries.get(baseline_arm)
    if not flag or not base:
        return "# Incomplete: both h3_qat_4 and stock_bf16 arm directories are required for Section 3 result block.\n"

    flag_all = flag["overall_590"]
    base_all = base["overall_590"]
    seeds = flag_all.get("seeds") or []
    repeats = len(seeds) if seeds else "null"
    first_seed = seeds[0] if seeds else "null"

    points_lines: list[str] = []
    for scope_key, label in (
        ("math500", "MATH-500 strict (3 seeds)"),
        ("aime_2024_2026_combined", "AIME 2024-2026 combined strict (3 seeds)"),
        ("aime_2024", "AIME 2024 strict (3 seeds)"),
        ("aime_2025", "AIME 2025 strict (3 seeds)"),
        ("aime_2026", "AIME 2026 strict (3 seeds)"),
    ):
        f_sub = flag["by_suite"].get(scope_key)
        b_sub = base["by_suite"].get(scope_key)
        if f_sub and b_sub and f_sub.get("n_completions") and b_sub.get("n_completions"):
            b_pct = round(100.0 * float(b_sub["strict_accuracy"]), 3)
            f_pct = round(100.0 * float(f_sub["strict_accuracy"]), 3)
            points_lines.append(f'    - {{label: "{label}", baseline: {b_pct}, value: {f_pct}}}')
    # Also include relaxed overall point for complete transparency
    b_rel = round(100.0 * float(base_all["relaxed_accuracy"]), 3)
    f_rel = round(100.0 * float(flag_all["relaxed_accuracy"]), 3)
    points_lines.append(f'    - {{label: "Overall-590 relaxed diagnostic (3 seeds)", baseline: {b_rel}, value: {f_rel}}}')

    b_main = round(100.0 * float(base_all["strict_accuracy"]), 3)
    f_main = round(100.0 * float(flag_all["strict_accuracy"]), 3)
    conditions = (
        "Standalone single-shot vLLM 0.32.0 (Halo 1.3.0), temp=1.0, top_p=0.95, top_k=64, "
        "max_tokens=6144, max_model_len=16384, max_num_batched_tokens=16384, enable_thinking=True, "
        "locked SymPy boxed grader across MATH-500 (500) + AIME 2024-2026 (90) x 3 seeds (1,770/arm)."
    )
    lines = [
        "result:",
        '  metric: "Sealed MATH-500 + AIME 2024-2026 strict boxed accuracy (3 seeds)"',
        '  unit: "%"',
        f"  baseline: {b_main}",
        f"  value: {f_main}",
        f"  repeats: {repeats}",
        f"  seed: {first_seed}",
        f'  conditions: "{conditions}"',
        "  points:",
        *points_lines,
    ]
    return "\n".join(lines) + "\n"


def aggregate_completed_arms(
    aggregate_dir: Path,
    *,
    flagship_arm: str = "h3_qat_4",
    n_resamples: int = 10_000,
    seed: int = 0,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Verify and aggregate completed sealed-eval arm directories with Holm-Bonferroni CIs."""
    agg_dir = repro.validate_out_dir(aggregate_dir) if write_outputs else aggregate_dir.resolve()
    if not agg_dir.is_dir():
        raise FileNotFoundError(f"aggregate directory not found: {agg_dir}")

    arm_order = sorted(SEALED_MODEL_ARMS.keys(), key=lambda k: SEALED_MODEL_ARMS[k].execution_order)
    rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    verification: dict[str, dict[str, Any]] = {}

    for arm_id in arm_order:
        arm_dir = agg_dir / arm_id
        comp_path = arm_dir / "completions.jsonl"
        summ_path = arm_dir / "summary.json"
        if not comp_path.is_file():
            continue
        actual_sha = sha256_file(comp_path)
        meta = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.is_file() else {}
        recorded_sha = meta.get("completions_sha256")
        if recorded_sha and recorded_sha != actual_sha:
            raise ValueError(f"{arm_id}: completions.jsonl SHA-256 mismatch ({actual_sha} != {recorded_sha})")
        digest_info = meta.get("digest_verification") or {}
        if summ_path.is_file() and digest_info and not digest_info.get("verified", False):
            raise ValueError(f"{arm_id}: digest_verification.verified is False in {summ_path}")
        rows = [json.loads(ln) for ln in comp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows_by_arm[arm_id] = rows
        arm_summaries[arm_id] = summarize_sealed_rows(rows)
        verification[arm_id] = {
            "completions_sha256": actual_sha,
            "n_rows": len(rows),
            "digest_verification": digest_info,
        }

    if not rows_by_arm:
        raise FileNotFoundError(f"no completed arm subdirectories with completions.jsonl found in {agg_dir}")

    # Primary pairwise contrasts: flagship vs every other PRIMARY_FOUR_ARMS arm (preserves historical m=9 Holm family)
    contrasts_strict: dict[str, dict[str, Any]] = {}
    contrasts_relaxed: dict[str, dict[str, Any]] = {}
    if flagship_arm in rows_by_arm:
        flag_rows = rows_by_arm[flagship_arm]
        for comp_arm in PRIMARY_FOUR_ARMS:
            if comp_arm == flagship_arm or comp_arm not in rows_by_arm:
                continue
            comp_rows = rows_by_arm[comp_arm]
            for scope in ("overall_590", "math500", "aime_2024_2026_combined"):
                f_sub = _filter_suite_rows(flag_rows, scope)
                c_sub = _filter_suite_rows(comp_rows, scope)
                if not f_sub or not c_sub:
                    continue
                cname = f"{flagship_arm}_vs_{comp_arm}::{scope}"
                contrasts_strict[cname] = paired_prompt_bootstrap(
                    f_sub, c_sub, "strict_correct", n_resamples=n_resamples, seed=seed
                )
                contrasts_relaxed[cname] = paired_prompt_bootstrap(
                    f_sub, c_sub, "relaxed_correct", n_resamples=n_resamples, seed=seed
                )

    holm_strict = holm_bonferroni_with_resolution(contrasts_strict)
    holm_relaxed = holm_bonferroni_with_resolution(contrasts_relaxed)
    for k, v in contrasts_strict.items():
        v.update(holm_strict[k])
    for k, v in contrasts_relaxed.items():
        v.update(holm_relaxed[k])

    # Dedicated Untrained Stock W4-4 control contrasts (strictly distinguishing matched causal vs descriptive comparisons)
    stock_w4_4_contrasts_strict: dict[str, dict[str, Any]] = {}
    stock_w4_4_contrasts_relaxed: dict[str, dict[str, Any]] = {}
    if "stock_w4_4" in rows_by_arm:
        control_pairs = (
            ("trained_w4_4", "stock_w4_4", "matched_causal", "Pure post-training SFT effect at fixed W4+INT4 PLE grid"),
            ("stock_w4_4", "stock_bf16", "matched_causal", "Pure untrained W4+INT4 PLE quantization drop from Stock BF16"),
            ("h3_qat_4", "stock_w4_4", "descriptive_multi_factor", "Combined 2-stage SFT/QAT + W3/W4 hybrid grid vs Untrained Stock W4-4"),
            ("google_w4_qat", "stock_w4_4", "descriptive_multi_factor", "Google W4 QAT (BF16 PLE) vs Untrained Stock W4-4 (INT4 PLE)"),
        )
        for lhs, rhs, ctype, note in control_pairs:
            if lhs not in rows_by_arm or rhs not in rows_by_arm:
                continue
            for scope in ("overall_590", "math500", "aime_2024_2026_combined"):
                l_sub_raw = _filter_suite_rows(rows_by_arm[lhs], scope)
                r_sub_raw = _filter_suite_rows(rows_by_arm[rhs], scope)
                if not l_sub_raw or not r_sub_raw:
                    continue
                l_sub, r_sub, common_seeds = _restrict_to_common_seeds(l_sub_raw, r_sub_raw)
                cname = f"{lhs}_vs_{rhs}::{scope}"
                stock_w4_4_contrasts_strict[cname] = {
                    "contrast_type": ctype,
                    "interpretation_note": note,
                    "compared_seeds": common_seeds,
                    **paired_prompt_bootstrap(l_sub, r_sub, "strict_correct", n_resamples=n_resamples, seed=seed),
                }
                stock_w4_4_contrasts_relaxed[cname] = {
                    "contrast_type": ctype,
                    "interpretation_note": note,
                    "compared_seeds": common_seeds,
                    **paired_prompt_bootstrap(l_sub, r_sub, "relaxed_correct", n_resamples=n_resamples, seed=seed),
                }
        holm_ctrl_s = holm_bonferroni_with_resolution(stock_w4_4_contrasts_strict)
        holm_ctrl_r = holm_bonferroni_with_resolution(stock_w4_4_contrasts_relaxed)
        for k, v in stock_w4_4_contrasts_strict.items():
            v.update(holm_ctrl_s[k])
        for k, v in stock_w4_4_contrasts_relaxed.items():
            v.update(holm_ctrl_r[k])

    # Strict Seed-0 vs archived Seed-0 matched comparison across all present arms (never Seed-0 vs 3-seed avg)
    seed0_arm_summaries: dict[str, dict[str, Any]] = {}
    seed0_rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm_id, arows in rows_by_arm.items():
        s0 = [r for r in arows if int(r["seed"]) == 0]
        if s0:
            seed0_rows_by_arm[arm_id] = s0
            seed0_arm_summaries[arm_id] = summarize_sealed_rows(s0)
    seed0_stock_w4_4_strict: dict[str, dict[str, Any]] = {}
    seed0_stock_w4_4_relaxed: dict[str, dict[str, Any]] = {}
    if "stock_w4_4" in seed0_rows_by_arm:
        s0_pairs = (
            ("trained_w4_4", "stock_w4_4", "matched_causal", "Seed-0 matched: pure SFT effect at fixed W4+INT4 PLE"),
            ("stock_w4_4", "stock_bf16", "matched_causal", "Seed-0 matched: pure untrained W4+INT4 PLE quantization drop"),
            ("h3_qat_4", "stock_w4_4", "descriptive_multi_factor", "Seed-0 matched: H3-QAT-4 vs Untrained Stock W4-4"),
            ("google_w4_qat", "stock_w4_4", "descriptive_multi_factor", "Seed-0 matched: Google W4 QAT vs Untrained Stock W4-4"),
        )
        for lhs, rhs, ctype, note in s0_pairs:
            if lhs not in seed0_rows_by_arm or rhs not in seed0_rows_by_arm:
                continue
            for scope in ("overall_590", "math500", "aime_2024_2026_combined"):
                l_sub = _filter_suite_rows(seed0_rows_by_arm[lhs], scope)
                r_sub = _filter_suite_rows(seed0_rows_by_arm[rhs], scope)
                if not l_sub or not r_sub:
                    continue
                cname = f"{lhs}_vs_{rhs}::{scope}"
                seed0_stock_w4_4_strict[cname] = {
                    "contrast_type": ctype,
                    "interpretation_note": note,
                    "compared_seeds": [0],
                    **paired_prompt_bootstrap(l_sub, r_sub, "strict_correct", n_resamples=n_resamples, seed=seed),
                }
                seed0_stock_w4_4_relaxed[cname] = {
                    "contrast_type": ctype,
                    "interpretation_note": note,
                    "compared_seeds": [0],
                    **paired_prompt_bootstrap(l_sub, r_sub, "relaxed_correct", n_resamples=n_resamples, seed=seed),
                }
        holm_s0_s = holm_bonferroni_with_resolution(seed0_stock_w4_4_strict)
        holm_s0_r = holm_bonferroni_with_resolution(seed0_stock_w4_4_relaxed)
        for k, v in seed0_stock_w4_4_strict.items():
            v.update(holm_s0_s[k])
        for k, v in seed0_stock_w4_4_relaxed.items():
            v.update(holm_s0_r[k])

    # Compact Markdown summary table
    md_lines = [
        "| Arm | Overall-590 Strict | Overall-590 Relaxed | MATH-500 Strict | AIME 24-26 Strict | Mean Tok | Tok/Correct (Strict) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_id in rows_by_arm:
        s = arm_summaries[arm_id]
        ov = s["overall_590"]
        m5 = s["by_suite"].get("math500")
        ai = s["by_suite"].get("aime_2024_2026_combined")
        m5_s = f"{100.0 * m5['strict_accuracy']:.2f}%" if m5 else "—"
        ai_s = f"{100.0 * ai['strict_accuracy']:.2f}%" if ai else "—"
        tpc = f"{ov['tokens_per_correct_strict']:.1f}" if ov.get("tokens_per_correct_strict") is not None else "—"
        md_lines.append(
            f"| `{arm_id}` | {100.0 * ov['strict_accuracy']:.2f}% | {100.0 * ov['relaxed_accuracy']:.2f}% "
            f"| {m5_s} | {ai_s} | {ov['mean_completion_tokens']:.1f} | {tpc} |"
        )
    markdown_table = "\n".join(md_lines) + "\n"
    yaml_snippet = _format_submission_result_yaml(arm_summaries=arm_summaries, flagship_arm=flagship_arm)

    report: dict[str, Any] = {
        "schema": "edgethink.sealed_eval_aggregated.v1",
        "aggregate_dir": str(agg_dir),
        "flagship_arm": flagship_arm,
        "arms_present": list(rows_by_arm.keys()),
        "arms_missing": [a for a in PRIMARY_FOUR_ARMS if a not in rows_by_arm],
        "optional_controls_present": [a for a in arm_order if a not in PRIMARY_FOUR_ARMS and a in rows_by_arm],
        "optional_controls_missing": [a for a in arm_order if a not in PRIMARY_FOUR_ARMS and a not in rows_by_arm],
        "verification": verification,
        "arms": arm_summaries,
        "paired_contrasts_strict_holm": contrasts_strict,
        "paired_contrasts_relaxed_holm": contrasts_relaxed,
        "markdown_table": markdown_table,
        "submission_result_yaml": yaml_snippet,
    }
    if stock_w4_4_contrasts_strict:
        report["stock_w4_4_control_contrasts_strict_holm"] = stock_w4_4_contrasts_strict
        report["stock_w4_4_control_contrasts_relaxed_holm"] = stock_w4_4_contrasts_relaxed
    if seed0_arm_summaries:
        report["seed0_matched_comparison"] = {
            "seed": 0,
            "disclosure": (
                "Strict Seed-0 vs archived Seed-0 comparison across all present arms; "
                "never compares a Seed-0 arm against 3-seed averages."
            ),
            "arms": seed0_arm_summaries,
            "stock_w4_4_seed0_contrasts_strict_holm": seed0_stock_w4_4_strict,
            "stock_w4_4_seed0_contrasts_relaxed_holm": seed0_stock_w4_4_relaxed,
        }
    if write_outputs:
        (agg_dir / "aggregated_4arm_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if "stock_w4_4" in rows_by_arm:
            (agg_dir / "aggregated_5arm_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (agg_dir / "submission_result_snippet.yaml").write_text(yaml_snippet, encoding="utf-8")
    return report


def build_hf_job_command_for_arm(
    arm_id: str,
    *,
    bucket: str = "johannn05/edgethink-runs",
    remote_prefix: str = "sealed_eval_final_20261210",
    h3_public_repo: Optional[str] = None,
    submit: bool = False,
) -> dict[str, Any]:
    """Generate the exact, CLI-verified HF Jobs launch command for one sealed-eval arm (owner-only)."""
    import shlex  # noqa: PLC0415

    arm = SEALED_MODEL_ARMS[arm_id]
    model_override = f" --h3-repo {h3_public_repo}" if (arm_id == "h3_qat_4" and h3_public_repo) else ""
    inner = (
        "mkdir -p /tmp/edgethink && "
        f"tar -xzf /outputs/{remote_prefix}/_inputs/edgethink_checkout.tar.gz -C /tmp/edgethink && "
        "cd /tmp/edgethink && export PYTHONPATH=/tmp/edgethink:/workspace && "
        "python3 -u scripts/edgethink/sealed_eval_runner.py "
        f"--arm {arm_id} --sealed-ok --download-hub "
        "--seeds 0,1,2 --max-tokens 6144 --concurrency 64 --gpu-memory-utilization 0.85 "
        f"--bucket-mount /outputs --out-dir /tmp/edgethink_sealed_eval "
        f"--publish-dir /outputs/{remote_prefix}"
        f"{model_override}"
    )
    argv = [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run",
        "--attempts", "1",
        "--name", f"edgethink-sealed-{arm_id.replace('_', '-')}",
        "--flavor", "rtx-pro-6000",
        "--timeout", f"{arm.timeout_minutes}m",
        "--secrets", "HF_TOKEN",
        "-e", "HF_HOME=/tmp/hf",
        "-e", "VLLM_ALLOW_INSECURE_SERIALIZATION=1",
        "-v", f"hf://buckets/{bucket}:/outputs",
        SERVING_IMAGE,
        "--",
        "bash", "-lc", inner,
    ]
    return {
        "arm_id": arm_id,
        "execution_order": arm.execution_order,
        "timeout_minutes": arm.timeout_minutes,
        "cap_usd": round(arm.timeout_minutes / 60.0 * RTX_PRO_6000_USD_PER_HOUR, 2),
        "inner_command": inner,
        "hf_jobs_argv": argv,
        "hf_jobs_command": shlex.join(argv),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hash-pinned sealed evaluation runner (primary 4 arms + untrained stock_w4_4 control).")
    p.add_argument(
        "--arm",
        choices=("all", "all5", *tuple(SEALED_MODEL_ARMS.keys())),
        default="all",
        help="Model arm to evaluate or plan ('all' = primary 4 arms; 'all5' = primary 4 + stock_w4_4).",
    )
    p.add_argument("--dry-run", action="store_true", help="Plan commands and reconcile $16 HF reserve; zero GPU/sealed access.")
    p.add_argument("--sealed-ok", action="store_true", help="Required for live sealed benchmark loading.")
    p.add_argument("--blind-only", action="store_true", help="Generate unscored blind completions only (never access gold answers or compute accuracy).")
    p.add_argument("--score-blind-arm", type=Path, default=None, help="Owner-only: score an arm directory containing completions_blind.jsonl locally.")
    p.add_argument("--local-sealed-dir", type=Path, default=None, help="Owner local directory containing math500/aime JSONLs.")
    p.add_argument("--download-hub", action="store_true", help="Download pinned public MATH-500 & AIME 2024-2026 inside owner job.")
    p.add_argument("--h3-repo", default=None, help="Override H3-QAT-4 repo ID (still enforces 83f8829e... SHA-256).")
    p.add_argument("--bucket-mount", type=Path, default=Path("/outputs"), help="Mounted HF bucket path (required for W4-4 repack).")
    p.add_argument("--publish-dir", type=Path, default=None, help="Optional durable private-bucket directory to copy outputs (never weights!).")
    p.add_argument("--bucket", default="johannn05/edgethink-runs")
    p.add_argument("--seeds", default="0,1,2", help="Comma-separated inference seeds.")
    p.add_argument("--max-tokens", type=int, default=6144)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--endpoint-mode", choices=("completions", "chat"), default="completions")
    p.add_argument("--baseline-completions", type=Path, default=None)
    p.add_argument(
        "--aggregate-dir",
        type=Path,
        default=None,
        help="Aggregate completed arm subdirs with SHA checks, paired bootstrap + Holm correction, and YAML snippet.",
    )
    p.add_argument("--n-resamples", type=int, default=10_000, help="Bootstrap resamples for --aggregate-dir.")
    p.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "edgethink_sealed_eval")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.score_blind_arm is not None:
        scored = score_blind_arm_dir(
            args.score_blind_arm,
            sealed_ok=bool(args.sealed_ok),
            local_sealed_dir=args.local_sealed_dir,
            download_hub=bool(args.download_hub),
        )
        print(json.dumps(scored, indent=2), flush=True)
        return 0
    if args.aggregate_dir is not None:
        agg = aggregate_completed_arms(
            args.aggregate_dir,
            n_resamples=int(args.n_resamples),
            write_outputs=True,
        )
        print(json.dumps(agg, indent=2), flush=True)
        return 0

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("--seeds must be distinct comma-separated integers, e.g. 0,1,2")

    if args.arm == "all":
        selected_arms = list(PRIMARY_FOUR_ARMS)
    elif args.arm == "all5":
        selected_arms = sorted(SEALED_MODEL_ARMS.keys(), key=lambda k: SEALED_MODEL_ARMS[k].execution_order)
    else:
        selected_arms = [args.arm]
    reconciliation = reconcile_sealed_eval_budget(selected_arms, n_prompts=590, n_seeds=len(seeds))
    plans = [
        build_hf_job_command_for_arm(a, bucket=args.bucket, h3_public_repo=args.h3_repo)
        for a in selected_arms
    ]

    if args.dry_run:
        report = {
            "schema": "edgethink.sealed_eval_plan.v1",
            "mode": "dry_run_zero_cost_zero_sealed_access",
            "serving_image": SERVING_IMAGE,
            "frozen_decoding": {**FROZEN_DECODING, "seeds": seeds, "max_tokens": args.max_tokens},
            "sealed_suites": SEALED_SUITES,
            "selected_arms": {k: asdict(SEALED_MODEL_ARMS[k]) for k in selected_arms},
            "budget_reconciliation": reconciliation,
            "hf_job_plans": plans,
        }
        print(json.dumps(report, indent=2), flush=True)
        return 0

    out_dir = repro.validate_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.blind_only:
        require_locked_math_grader()

    items, suite_manifest = load_sealed_suites(
        sealed_ok=bool(args.sealed_ok),
        local_sealed_dir=args.local_sealed_dir,
        download_hub=bool(args.download_hub),
    )
    if args.blind_only:
        # Immediately strip gold answers and raw text duplicates from memory before inference starts.
        items = [{"id": it["id"], "suite": it["suite"], "problem": it["problem"]} for it in items]

    baseline_rows: Optional[list[dict[str, Any]]] = None
    if args.baseline_completions is not None and not args.blind_only:
        baseline_rows = [
            json.loads(ln) for ln in args.baseline_completions.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]

    all_summaries: dict[str, Any] = {}
    for arm_id in selected_arms:
        arm = SEALED_MODEL_ARMS[arm_id]
        model_ref = args.h3_repo if (arm_id == "h3_qat_4" and args.h3_repo) else arm.repo_id
        revision = arm.revision
        work_arm_dir = out_dir / arm_id
        work_arm_dir.mkdir(parents=True, exist_ok=True)
        # Ephemeral local-disk staging strictly OUTSIDE work_arm_dir so 0 bytes of weights ever copy to HF bucket!
        ephemeral_staging = Path(tempfile.gettempdir()) / f"edgethink_ephemeral_stage_{arm_id}_{os.getpid()}"
        proc = None
        pack_meta: Optional[dict[str, Any]] = None
        t_arm_start = time.monotonic()
        try:
            if arm.source_kind == "bucket_master_repack":
                packed_path = stage_w4_4_packed_checkpoint(
                    bucket_mount=args.bucket_mount,
                    work_dir=ephemeral_staging,
                    arm=arm,
                )
                model_ref = str(packed_path)
                revision = None
                digest_info = verify_checkpoint_digest(packed_path, arm)
            elif arm.source_kind == "stock_ephemeral_repack":
                t_pack = time.monotonic()
                packed_path, pack_meta = stage_stock_w4_4_packed_checkpoint(
                    work_dir=ephemeral_staging,
                    arm=arm,
                )
                model_ref = str(packed_path)
                revision = None
                digest_info = {
                    "arm_id": arm_id,
                    "verified": True,
                    "source_stock_bf16_sha256": pack_meta["source_stock_bf16_sha256"],
                    "served_decoder_linear_sha256": pack_meta["served_decoder_linear_sha256"],
                    "embed_tokens_sha256": pack_meta.get("embed_tokens_sha256"),
                    "model_safetensors_bytes": pack_meta["packed_model_safetensors_bytes"],
                    "model_safetensors_sha256": pack_meta["packed_model_safetensors_sha256"],
                    "serialized_checkpoint_gib": pack_meta.get("serialized_checkpoint_gib"),
                    "numerical_decoder_bpw": pack_meta.get("numerical_decoder_bpw"),
                    "physical_decoder_bpw": pack_meta.get("physical_decoder_bpw"),
                    "ple_stats": pack_meta.get("ple_stats"),
                    "pack_wall_seconds": round(time.monotonic() - t_pack, 2),
                }
            elif arm.expected_safetensors_sha256:
                from huggingface_hub import snapshot_download  # noqa: PLC0415

                snap = Path(snapshot_download(repo_id=model_ref, revision=revision))
                digest_info = verify_checkpoint_digest(snap, arm)
                model_ref = str(snap)
                revision = None
            else:
                digest_info = {"arm_id": arm_id, "verified": True, "revision_pinned": revision}

            from transformers import AutoTokenizer  # noqa: PLC0415

            tok = AutoTokenizer.from_pretrained(model_ref, revision=revision)
            vllm_log_path = work_arm_dir / f"vllm_{arm_id}.log"
            t_srv = time.monotonic()
            proc = repro.start_local_vllm_server(
                model_ref,
                revision=revision,
                port=args.port,
                served_model_name=arm_id,
                max_model_len=FROZEN_DECODING["max_model_len"],
                max_num_batched_tokens=FROZEN_DECODING["max_num_batched_tokens"],
                gpu_memory_utilization=args.gpu_memory_utilization,
                log_path=vllm_log_path,
                startup_timeout=600.0,
                reasoning_parser=None if args.endpoint_mode == "completions" else "gemma4",
            )
            startup_s = round(time.monotonic() - t_srv, 2)
            kernel_check = inspect_vllm_log_kernels(vllm_log_path)
            t_eval = time.monotonic()
            rows = run_arm_against_vllm(
                arm=arm,
                base_url=f"http://127.0.0.1:{args.port}",
                served_model_name=arm_id,
                items=items,
                seeds=seeds,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
                endpoint_mode=args.endpoint_mode,
                tokenizer=tok,
                blind_only=bool(args.blind_only),
            )
            eval_s = round(time.monotonic() - t_eval, 2)
            req_errors = sum(1 for r in rows if r.get("request_error_type"))

            if args.blind_only:
                blind_path = work_arm_dir / "completions_blind.jsonl"
                with open(blind_path, "w", encoding="utf-8", newline="\n") as fh:
                    for row in rows:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                arm_summary = {
                    "schema": "edgethink.sealed_eval_blind_operational.v1",
                    "arm_id": arm_id,
                    "display_name": arm.display_name,
                    "blind_only": True,
                    "graded": False,
                    "owner_gold_accessed": False,
                    "digest_verification": digest_info,
                    "vllm_kernel_check": kernel_check,
                    "startup_seconds": startup_s,
                    "eval_seconds": eval_s,
                    "total_arm_seconds": round(time.monotonic() - t_arm_start, 2),
                    "request_errors": req_errors,
                    "completions_blind_file": blind_path.name,
                    "completions_blind_bytes": blind_path.stat().st_size,
                    "completions_blind_sha256": sha256_file(blind_path),
                    "suite_manifest": suite_manifest,
                    **summarize_blind_operational(rows),
                }
                (work_arm_dir / "operational_summary.json").write_text(
                    json.dumps(arm_summary, indent=2) + "\n", encoding="utf-8"
                )
            else:
                comp_path = work_arm_dir / "completions.jsonl"
                with open(comp_path, "w", encoding="utf-8", newline="\n") as fh:
                    for row in rows:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                if arm_id == "stock_bf16" and baseline_rows is None:
                    baseline_rows = rows
                arm_summary = {
                    "arm_id": arm_id,
                    "display_name": arm.display_name,
                    "digest_verification": digest_info,
                    "vllm_kernel_check": kernel_check,
                    "startup_seconds": startup_s,
                    "eval_seconds": eval_s,
                    "request_errors": req_errors,
                    "completions_file": comp_path.name,
                    "completions_sha256": sha256_file(comp_path),
                    **summarize_sealed_rows(rows, baseline_rows=None if arm_id == "stock_bf16" else baseline_rows),
                }
                (work_arm_dir / "summary.json").write_text(json.dumps(arm_summary, indent=2) + "\n", encoding="utf-8")
            all_summaries[arm_id] = arm_summary
        finally:
            repro.stop_local_vllm_server(proc)
            shutil.rmtree(ephemeral_staging, ignore_errors=True)
            if args.publish_dir is not None:
                pub_arm = args.publish_dir / arm_id
                pub_arm.mkdir(parents=True, exist_ok=True)
                pub_names = (
                    ("completions_blind.jsonl", "operational_summary.json", f"vllm_{arm_id}.log")
                    if args.blind_only
                    else ("completions.jsonl", "summary.json", f"vllm_{arm_id}.log")
                )
                for fname in pub_names:
                    src_f = work_arm_dir / fname
                    if src_f.is_file():
                        shutil.copy2(src_f, pub_arm / fname)

    final_report = {
        "schema": "edgethink.sealed_eval_blind_result.v1" if args.blind_only else "edgethink.sealed_eval_result.v1",
        "blind_only": bool(args.blind_only),
        "serving_image": SERVING_IMAGE,
        "frozen_decoding": {**FROZEN_DECODING, "seeds": seeds, "max_tokens": args.max_tokens},
        "suite_manifest": suite_manifest,
        "budget_reconciliation": reconciliation,
        "arms": all_summaries,
    }
    summary_name = "sealed_eval_blind_operational_summary.json" if args.blind_only else "sealed_eval_summary.json"
    (out_dir / summary_name).write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    if args.publish_dir is not None:
        for arm_id in selected_arms:
            pub_arm = args.publish_dir / arm_id
            pub_arm.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_dir / summary_name, pub_arm / summary_name)
    print(json.dumps(final_report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
