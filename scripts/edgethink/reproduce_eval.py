"""EdgeThink standalone evaluation reproduction harness for Halo 1.3.0 / vLLM 0.32.0.

Runs cleanly inside ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` on a single GPU
(``1x NVIDIA RTX 6000 PRO`` 96 GB; Hopper/Blackwell SM90/SM100/SM120 with >=24 GB VRAM for
side-by-side Stock BF16 vs H3-QAT-4) with:
- ZERO additional pip packages
- ZERO private credentials required (``--anonymous`` strips HF tokens and enforces ``token=False``)
- ZERO modifications to protected upstream Halo files
- ZERO redistribution of third-party benchmark text or protected owner-only files
- Explicit ``--report_to=none`` enforcement (no external logging or uploads)
- Strict output isolation outside the repository tree (defaults to ``/tmp/edgethink_eval_out``)
- Support for BOTH automatic local ``vllm serve`` AND an existing external ``VLLM_SERVER_URL``

Primary 590-item public mathematics reproduction (1 decoding seed default, ~18 min on 1x RTX 6000 PRO):
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME=/tmp/edgethink_empty_hf \\
      python3 scripts/edgethink/reproduce_eval.py \\
        --suite math590_public \\
        --base-model google/gemma-4-E4B-it \\
        --base-revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c \\
        --trained-model johannn05/edgethink-gemma4-e4b-h3-qat-4 \\
        --trained-revision eaad65b60fe31dfd12a1c01374808e6a6cc85571 \\
        --seeds 0 --anonymous --out-dir /tmp/edgethink_eval_out --report_to=none

Optional 3-seed reproduction (pass ``--seeds 0,1,2``; single-model ``finetune.eval_command`` mode):
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME=/tmp/edgethink_empty_hf \\
      python3 scripts/edgethink/reproduce_eval.py \\
        --suite math590_public \\
        --model johannn05/edgethink-gemma4-e4b-h3-qat-4 \\
        --revision eaad65b60fe31dfd12a1c01374808e6a6cc85571 \\
        --seeds 0,1,2 --anonymous --out-dir /tmp/edgethink_eval_out --report_to=none

Secondary 60-item fast integration smoke test (retained historical check):
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME=/tmp/edgethink_empty_hf \\
      python3 scripts/edgethink/reproduce_eval.py \\
        --suite smoke_math_60 \\
        --base-model google/gemma-4-E4B-it \\
        --base-revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c \\
        --trained-model johannn05/edgethink-gemma4-e4b-h3-qat-4 \\
        --trained-revision eaad65b60fe31dfd12a1c01374808e6a6cc85571 \\
        --seeds 0 --anonymous --out-dir /tmp/edgethink_smoke60_out --report_to=none
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics as _stats
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

DEFAULT_OUT_DIR = "/tmp/edgethink_eval_out"
DEFAULT_PORT = 8000
DEFAULT_SERVED_NAME = "edgethink-eval"
DEFAULT_MAX_MODEL_LEN = 16384
DEFAULT_MAX_NUM_BATCHED_TOKENS = 16384
DEFAULT_MAX_TOKENS = 6144
DEFAULT_CONCURRENCY = 8
DEFAULT_MATH590_CONCURRENCY = 64
DEFAULT_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
DEFAULT_CONTAINER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
DEFAULT_HARDWARE_REQUIREMENT = "RTX 6000 PRO (1x 96 GB GPU; >=24 GB Hopper/Blackwell SM90/SM100/SM120 for side-by-side BF16+H3)"
DEFAULT_BASE_MODEL = "google/gemma-4-E4B-it"
DEFAULT_BASE_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
DEFAULT_TRAINED_MODEL = "johannn05/edgethink-gemma4-e4b-h3-qat-4"
DEFAULT_TRAINED_REVISION = "eaad65b60fe31dfd12a1c01374808e6a6cc85571"
DEFAULT_TRAINED_SAFETENSORS_SHA256 = "83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3"
DEFAULT_SMOKE60_DATASET = "johannn05/edgethink-gemma4-e4b-datasets"
DEFAULT_SMOKE60_REVISION = "a7af9386c1a253d2993e2fe4a85c5b05fb1f0500"
DEFAULT_SMOKE60_FILE = "eval/style_controlled_math_60.jsonl"
_SEALED_DIR = (REPO_ROOT / "reference").resolve()

# Pinned public ungated upstream HF repositories for the 590-item public math evaluation suite.
# Loaded directly from upstream Hub at runtime (token=False) with exact SHA-256 verification so
# zero third-party benchmark text is redistributed in this repository and zero owner-only files are touched.
PUBLIC_MATH590_SUITES: dict[str, dict[str, Any]] = {
    "math500": {
        "suite": "math500",
        "n_items": 500,
        "repo_id": "HuggingFaceH4/MATH-500",
        "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "hub_filename": "test.jsonl",
        "hub_split": "test",
        "expected_sha256": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
        "upstream_license_note": "Public ungated HF Hub dataset (MATH-500; fetched directly, not redistributed)",
    },
    "aime_2024": {
        "suite": "aime_2024",
        "n_items": 30,
        "repo_id": "HuggingFaceH4/aime_2024",
        "revision": "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
        "hub_filename": "data/train-00000-of-00001.parquet",
        "hub_split": "train",
        "expected_sha256": "26139847601a5037c237d5928b195e7260ca8074cf4f264b794af42847f79ccf",
        "upstream_license_note": "Public ungated HF Hub dataset (AIME 2024; fetched directly, not redistributed)",
    },
    "aime_2025": {
        "suite": "aime_2025",
        "n_items": 30,
        "repo_id": "MathArena/aime_2025",
        "revision": "c94da77eb22bbd6439e62a323bec18493a421302",
        "hub_filename": "data/train-00000-of-00001.parquet",
        "hub_split": "train",
        "expected_sha256": "9f9066ff48ad2e31f9bf1b1ac6d5e80693195f987985f2859f89dd25ffa51c2d",
        "upstream_license_note": "Public ungated HF Hub dataset (CC-BY-NC-SA-4.0; fetched directly, not redistributed)",
    },
    "aime_2026": {
        "suite": "aime_2026",
        "n_items": 30,
        "repo_id": "MathArena/aime_2026",
        "revision": "d61f486805306e6e6b5913504c07763a99e1b112",
        "hub_filename": "data/train-00000-of-00001.parquet",
        "hub_split": "train",
        "expected_sha256": "ae72853349a46c5f08666feb42db2d09fb4ac4fd4768c726b29702df21c7768e",
        "upstream_license_note": "Public ungated HF Hub dataset (CC-BY-NC-SA-4.0; fetched directly, not redistributed)",
    },
}

EXPECTED_MATH590_PROMPT_SET_SHA256: dict[str, str] = {
    "math500": "d7bd0d3f0b4b75e375ab8f9693d46375bc8bf7a88c328fcfb63fef4967c87e94",
    "aime_2024_2026": "c7f1f59d7802cf1206d90451d5f0907e633c544fa2bb9ffde0f981f998638f76",
}

EXPECTED_MATH500_ORDER_SHA256: dict[str, str] = {
    "ordered_unique_id_sha256": "f59cccea6ec23dc33ee15d110c013a2eac63fad91327b4d3ac4ba3445d874e53",
    "ordered_problem_sha256": "f22dc40b368e944c869f4ace76db512dca936e3fb17a063e123930ef4e86f005",
}

ARCHIVED_SEALED_EQUIVALENCE_DISCLOSURE = (
    "Public upstream Hub reproduction fetches pinned files directly via token=False "
    "(HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be; test.jsonl SHA-256 "
    "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132; ordered_unique_id_sha256 "
    "f59cccea6ec23dc33ee15d110c013a2eac63fad91327b4d3ac4ba3445d874e53; ordered_problem_sha256 "
    "f22dc40b368e944c869f4ace76db512dca936e3fb17a063e123930ef4e86f005) and runs live stochastic "
    "vLLM decoding; it does NOT silently claim exact equivalence to the archived owner-sealed run."
)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def validate_out_dir(out_dir: Path, *, repo_root: Path = REPO_ROOT) -> Path:
    """Refuse writing outputs inside the repository checkout tree."""
    resolved = out_dir.resolve()
    if _is_relative_to(resolved, repo_root):
        raise ValueError(
            f"--out-dir ({resolved}) lies inside the repository tree ({repo_root}); "
            f"write outputs outside the repo (e.g. /tmp/edgethink_eval_out)."
        )
    return resolved


def validate_eval_file(eval_file: Path) -> Path:
    """Refuse reading from the sealed ``reference/`` directory."""
    resolved = eval_file.resolve()
    if _is_relative_to(resolved, _SEALED_DIR):
        raise ValueError(f"--eval-file ({resolved}) must not reference sealed directory {_SEALED_DIR}")
    if not resolved.is_file():
        raise FileNotFoundError(f"eval file not found: {resolved}")
    return resolved


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prompt_set_sha256(prompts: Sequence[str]) -> str:
    digests = sorted(hashlib.sha256(p.encode("utf-8")).hexdigest() for p in prompts)
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()


def _ordered_id_sha256(raw_ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(str(x) for x in raw_ids).encode("utf-8")).hexdigest()


def _ordered_problem_sha256(prompts: Sequence[str]) -> str:
    digests = [hashlib.sha256(p.encode("utf-8")).hexdigest() for p in prompts]
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()


def validate_canonical_math_prompt(rendered: str, *, require_chat_template: bool = True) -> None:
    """Verify rendered Gemma-4 math prompt formatting (canonical single-turn template, no double markers).

    Matches ``google/gemma-4-E4B-it@4ecc2ba6`` Hub ``chat_template.jinja`` with ``enable_thinking=True``:
    ``<bos><|turn>system\\n<|think|>\\n<turn|>\\n<|turn>user\\n...<turn|>\\n<|turn>model\\n``.
    """
    if not rendered or not rendered.strip():
        raise ValueError("rendered math prompt is empty")
    if not require_chat_template:
        return
    if not rendered.startswith("<bos>") or rendered.count("<bos>") != 1:
        raise ValueError(f"rendered prompt must start with exactly one <bos> marker (found {rendered.count('<bos>')})")
    if "<|turn>user\n" not in rendered or "<turn|>" not in rendered or "<|turn>model\n" not in rendered:
        raise ValueError("rendered prompt missing canonical Gemma-4 <|turn>user/<turn|>/<|turn>model markers")
    if rendered.count("<|turn>user\n") != 1 or rendered.count("<|turn>model\n") != 1:
        raise ValueError("rendered prompt contains duplicate Gemma-4 turn markers (possible double templating)")
    if not rendered.endswith("<|turn>model\n"):
        raise ValueError("rendered prompt must end with canonical Gemma-4 <|turn>model\\n generation prompt")
    if "<|think|>" not in rendered:
        raise ValueError("rendered prompt missing canonical Gemma-4 enable_thinking=True <|think|> marker")


def safe_numeric_answers_match(
    candidate: Optional[str],
    gold: Optional[str],
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-9,
) -> bool:
    """Zero-eval AST-allowlisted scalar numeric comparison for sensitivity diagnostics only."""
    if not candidate or not gold:
        return False
    import math  # noqa: PLC0415
    import supp_reporting_audit_addendum as audit_add  # noqa: PLC0415

    cand_val = audit_add.safe_eval_numeric_boxed(str(candidate))
    gold_val = audit_add.safe_eval_numeric_boxed(str(gold))
    if cand_val is None or gold_val is None:
        return False
    return math.isclose(cand_val, gold_val, rel_tol=rel_tol, abs_tol=abs_tol)


def _read_public_parquet_rows(fp: Path, *, repo_id: str, split: str) -> list[dict[str, Any]]:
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

    qs = urllib.parse.urlencode({"dataset": repo_id, "config": "default", "split": split, "offset": 0, "length": 100})
    url = f"https://datasets-server.huggingface.co/rows?{qs}"
    with urllib.request.urlopen(url, timeout=60.0) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [dict(entry["row"]) for entry in (payload.get("rows") or [])]


def load_public_math590_suite(
    *,
    suites: Sequence[str] = ("math500", "aime_2024", "aime_2025", "aime_2026"),
    smoke_limit: Optional[int] = None,
    anonymous: bool = True,
    download_fn: Optional[Callable[..., str]] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch and SHA-256-verify pinned public math suites directly from upstream HF repos."""
    if download_fn is None:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        download_fn = hf_hub_download

    items: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {}
    math500_raw_ids: list[str] = []
    for suite_name in suites:
        if suite_name not in PUBLIC_MATH590_SUITES:
            raise ValueError(f"unknown public math suite {suite_name!r}")
        spec = PUBLIC_MATH590_SUITES[suite_name]
        hub_file = str(spec["hub_filename"])
        dl_kwargs: dict[str, Any] = {
            "repo_id": spec["repo_id"],
            "filename": hub_file,
            "repo_type": "dataset",
            "revision": spec["revision"],
        }
        if anonymous:
            dl_kwargs["token"] = False
        fp = Path(download_fn(**dl_kwargs))
        actual_sha = _sha256_file(fp)
        if actual_sha != spec["expected_sha256"]:
            raise ValueError(
                f"{suite_name}: upstream Hub file SHA-256 mismatch {actual_sha} != {spec['expected_sha256']}"
            )
        if hub_file.endswith(".jsonl"):
            rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        elif hub_file.endswith(".parquet"):
            rows = _read_public_parquet_rows(fp, repo_id=str(spec["repo_id"]), split=str(spec["hub_split"]))
        else:
            raise ValueError(f"unsupported upstream filename: {hub_file}")
        if len(rows) != int(spec["n_items"]):
            raise ValueError(f"{suite_name}: loaded {len(rows)} rows, expected {spec['n_items']}")
        for idx, row in enumerate(rows):
            raw_problem = str(row.get("problem") or row.get("question") or row.get("prompt") or "")
            problem = raw_problem.strip()
            answer = row.get("answer") if "answer" in row else row.get("gold")
            if not problem or answer is None:
                raise ValueError(f"{suite_name}[{idx}] missing problem or answer")
            raw_id = row.get("unique_id")
            if raw_id is None:
                raw_id = row.get("problem_idx")
            if raw_id is None:
                raw_id = row.get("id")
            if raw_id is None:
                raw_id = str(idx)
            if suite_name == "math500":
                math500_raw_ids.append(str(raw_id))
            items.append(
                {
                    "id": f"{suite_name}:{raw_id}",
                    "suite": suite_name,
                    "answer_type": "math",
                    "problem": problem,
                    "_raw_problem": raw_problem,
                    "answer": str(answer).strip(),
                }
            )
        manifest[suite_name] = {
            "n_items": len(rows),
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "hub_filename": hub_file,
            "sha256": actual_sha,
            "sha256_verified": True,
            "upstream_license_note": spec["upstream_license_note"],
        }

    verified_prompt_sets: dict[str, str] = {}
    if "math500" in manifest:
        m5_raw = [it["_raw_problem"] for it in items if it["suite"] == "math500"]
        m5_sha = _prompt_set_sha256(m5_raw)
        if m5_sha != EXPECTED_MATH590_PROMPT_SET_SHA256["math500"]:
            raise ValueError(f"MATH-500 prompt_set_sha256 mismatch: {m5_sha}")
        m5_ord_id = _ordered_id_sha256(math500_raw_ids)
        if m5_ord_id != EXPECTED_MATH500_ORDER_SHA256["ordered_unique_id_sha256"]:
            raise ValueError(f"MATH-500 ordered_unique_id_sha256 mismatch: {m5_ord_id}")
        m5_ord_prob = _ordered_problem_sha256(m5_raw)
        if m5_ord_prob != EXPECTED_MATH500_ORDER_SHA256["ordered_problem_sha256"]:
            raise ValueError(f"MATH-500 ordered_problem_sha256 mismatch: {m5_ord_prob}")
        manifest["math500"]["ordered_unique_id_sha256"] = m5_ord_id
        manifest["math500"]["ordered_problem_sha256"] = m5_ord_prob
        manifest["math500"]["item_order_verified"] = True
        verified_prompt_sets["math500"] = m5_sha
    if {"aime_2024", "aime_2025", "aime_2026"}.issubset(manifest):
        ai_sha = _prompt_set_sha256([it["_raw_problem"] for it in items if it["suite"].startswith("aime_")])
        if ai_sha != EXPECTED_MATH590_PROMPT_SET_SHA256["aime_2024_2026"]:
            raise ValueError(f"AIME-2024-2026 prompt_set_sha256 mismatch: {ai_sha}")
        verified_prompt_sets["aime_2024_2026"] = ai_sha
    manifest["prompt_set_sha256_verified"] = verified_prompt_sets
    manifest["archived_sealed_equivalence_disclosure"] = ARCHIVED_SEALED_EQUIVALENCE_DISCLOSURE

    if smoke_limit is not None:
        if smoke_limit <= 0:
            raise ValueError(f"--smoke-limit must be positive, got {smoke_limit}")
        items = items[:smoke_limit]
    return items, manifest


def parse_seeds(seeds_arg: Optional[str | Sequence[str]], legacy_seed: Optional[int]) -> list[int]:
    """Parse ``--seeds`` (accepting both ``0,1,2`` and ``0 1 2``; default ``[0]``) or legacy ``--seed``."""
    if seeds_arg is not None:
        tokens: list[str] = []
        raw_parts = [seeds_arg] if isinstance(seeds_arg, str) else list(seeds_arg)
        for part in raw_parts:
            for piece in str(part).split(","):
                piece = piece.strip()
                if piece:
                    tokens.append(piece)
        parsed = [int(s) for s in tokens]
        if not parsed or len(set(parsed)) != len(parsed):
            raise ValueError("--seeds must be distinct integers, e.g. '0', '0,1,2', or '0 1 2'")
        return parsed
    if legacy_seed is not None:
        return [int(legacy_seed)]
    return [0]


def load_eval_items(
    *,
    eval_file: Optional[Path] = None,
    eval_dataset: Optional[str] = None,
    eval_dataset_file: str = "dev_math.jsonl",
    eval_dataset_revision: Optional[str] = None,
    suite: Optional[str] = None,
    smoke_limit: Optional[int] = None,
    anonymous: bool = False,
) -> list[dict[str, Any]]:
    """Load non-sealed evaluation items from a pinned built-in suite, local JSONL, or public HF dataset repo."""
    if suite == "math590_public":
        items, _manifest = load_public_math590_suite(smoke_limit=smoke_limit, anonymous=anonymous)
        return items
    if suite == "math500_public":
        items, _manifest = load_public_math590_suite(suites=("math500",), smoke_limit=smoke_limit, anonymous=anonymous)
        return items
    if suite == "smoke_math_60" and eval_file is None and eval_dataset is None:
        eval_dataset = DEFAULT_SMOKE60_DATASET
        eval_dataset_file = DEFAULT_SMOKE60_FILE
        eval_dataset_revision = DEFAULT_SMOKE60_REVISION

    if eval_file is not None:
        path = validate_eval_file(eval_file)
    elif eval_dataset:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        dl_kwargs: dict[str, Any] = {
            "repo_id": eval_dataset,
            "filename": eval_dataset_file,
            "repo_type": "dataset",
            "revision": eval_dataset_revision,
        }
        if anonymous:
            dl_kwargs["token"] = False
        try:
            downloaded = hf_hub_download(**dl_kwargs)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "401" in msg or "403" in msg or "gated" in msg.lower():
                raise RuntimeError(
                    f"HF Hub access refused for {eval_dataset!r} (anonymous={anonymous}). "
                    "Distinguish public ungated datasets (anonymous reproduction) from upstream gated "
                    "repositories requiring legitimate license acceptance and a read-only HF_TOKEN."
                ) from exc
            raise
        path = Path(downloaded)
    else:
        raise ValueError("either --eval-file or --eval-dataset must be provided")

    items = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if smoke_limit is not None:
        if smoke_limit <= 0:
            raise ValueError(f"--smoke-limit must be positive, got {smoke_limit}")
        items = items[:smoke_limit]
    if not items:
        raise ValueError(f"no evaluation items loaded from {path}")
    if any("problem_pointer" in it and not (it.get("problem") or it.get("question") or it.get("prompt")) for it in items):
        raise ValueError(
            f"{path} contains hash-verified pointer records without reconstructed prompt text; "
            "either evaluate a direct-text suite (e.g. eval/cal72_dev.jsonl or eval/style_controlled_math_60.jsonl) "
            "or reconstruct pointer rows first via scripts/edgethink/build_dataset_release_bundle.py."
        )
    return items


def build_user_prompt(item: Mapping[str, Any]) -> str:
    """Format an evaluation prompt consistently with Gemma-4's boxed final-answer convention."""
    text = str(item.get("problem") or item.get("question") or item.get("prompt") or "").strip()
    if not text:
        raise ValueError(f"item {item.get('id')!r} has empty problem/question/prompt")
    ans_type = str(item.get("answer_type") or "math").lower()
    if "\\boxed{" not in text:
        if ans_type == "mcq":
            text = f"{text}\n\nPut only the single option letter (A, B, C, or D) in \\boxed{{}}."
        else:
            text = f"{text}\n\nPut your final answer in \\boxed{{}}."
    return text


def grade_response(
    item: Mapping[str, Any],
    raw_content: str,
    reasoning_text: str = "",
    *,
    require_mode_compliant: bool = False,
) -> dict[str, Any]:
    """Deterministically grade a response locally using Halo/EdgeThink math & STEM graders."""
    from evaluation.parsing import answers_match, extract_boxed_answer, parse_gemma4_thinking  # noqa: PLC0415
    import unboxed_answer_audit as unboxed_audit  # noqa: PLC0415

    ans_type = str(item.get("answer_type") or "math").lower()
    gold = item.get("gold") if "gold" in item else item.get("answer")
    if gold is None:
        return {"gradable": False, "correct": None, "relaxed_correct": None, "extracted": None, "reason": "no_gold_in_item"}

    if require_mode_compliant and ans_type == "math" and not reasoning_text:
        # Exact parity with sealed_eval_runner.grade_math_strict_and_relaxed on raw /v1/completions text
        parsed = parse_gemma4_thinking(raw_content or "")
        boxed = extract_boxed_answer(parsed.answer_text) if parsed.compliant and parsed.answer_text else None
        strict_ok = bool(boxed is not None and answers_match(boxed, str(gold)))
        relaxed_hit = boxed if strict_ok else unboxed_audit.relaxed_match(raw_content or "", str(gold))
        relaxed_ok = bool(strict_ok or relaxed_hit is not None)
        sn_strict = bool(strict_ok or (boxed is not None and safe_numeric_answers_match(boxed, str(gold))))
        sn_relaxed = bool(
            relaxed_ok
            or sn_strict
            or (relaxed_hit is not None and safe_numeric_answers_match(relaxed_hit, str(gold)))
        )
        reason = (
            "sympy_math_match"
            if strict_ok
            else ("non_compliant_or_no_boxed" if boxed is None else "math_mismatch")
        )
        return {
            "gradable": True,
            "correct": strict_ok,
            "relaxed_correct": relaxed_ok,
            "safe_numeric_sensitivity_strict": sn_strict,
            "safe_numeric_sensitivity_relaxed": sn_relaxed,
            "safe_numeric_sensitivity_rescued_strict": bool(sn_strict and not strict_ok),
            "safe_numeric_sensitivity_rescued_relaxed": bool(sn_relaxed and not relaxed_ok),
            "mode_compliant": bool(parsed.compliant),
            "extracted": boxed,
            "relaxed_extracted": relaxed_hit,
            "reason": reason,
        }

    # Prefer explicit post-channel content; fall back to splitting Gemma-4 tags if server had no reasoning parser
    visible = raw_content or ""
    if "<channel|>" in visible:
        parsed = parse_gemma4_thinking(visible)
        visible = parsed.answer_text or ""
    visible = visible.replace("<turn|>", "").replace("<eos>", "").strip()

    canonical = (
        f"<|channel>thought\n{reasoning_text}<channel|>{visible}"
        if reasoning_text or "<|channel>" not in visible
        else visible
    )

    if ans_type == "math":
        extracted = extract_boxed_answer(visible) if visible else None
        strict_ok = bool(extracted is not None and answers_match(extracted, str(gold)))
        relaxed_hit = extracted if strict_ok else unboxed_audit.relaxed_match(canonical, str(gold))
        relaxed_ok = bool(strict_ok or relaxed_hit is not None)
        sn_strict = bool(strict_ok or (extracted is not None and safe_numeric_answers_match(extracted, str(gold))))
        sn_relaxed = bool(
            relaxed_ok
            or sn_strict
            or (relaxed_hit is not None and safe_numeric_answers_match(relaxed_hit, str(gold)))
        )
        reason = (
            "sympy_math_match"
            if strict_ok
            else ("no_boxed_in_visible_answer" if extracted is None else "math_mismatch")
        )
        return {
            "gradable": True,
            "correct": strict_ok,
            "relaxed_correct": relaxed_ok,
            "safe_numeric_sensitivity_strict": sn_strict,
            "safe_numeric_sensitivity_relaxed": sn_relaxed,
            "safe_numeric_sensitivity_rescued_strict": bool(sn_strict and not strict_ok),
            "safe_numeric_sensitivity_rescued_relaxed": bool(sn_relaxed and not relaxed_ok),
            "extracted": extracted,
            "relaxed_extracted": relaxed_hit,
            "reason": reason,
        }

    # For non-math STEM / MCQ items, delegate to wave_g_verify.verify_answer_v2
    import wave_g_verify as verify  # noqa: PLC0415

    norm_item = {
        "id": str(item.get("id") or ""),
        "answer_type": ans_type,
        "gold": gold,
        "gold_unit": item.get("gold_unit"),
        "tolerance": item.get("tolerance", item.get("relative_tolerance")),
        "relative_tolerance": item.get("relative_tolerance"),
    }
    res = verify.verify_answer_v2(norm_item, canonical)
    ok = bool(res.get("correct"))
    return {
        "gradable": True,
        "correct": ok,
        "relaxed_correct": ok,
        "extracted": res.get("extracted"),
        "relaxed_extracted": res.get("extracted"),
        "reason": str(res.get("reason") or ""),
    }


def _http_get_json(url: str, timeout: float = 10.0) -> tuple[int, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as reply:
        raw = reply.read().decode("utf-8", errors="replace")
        try:
            return int(reply.status), json.loads(raw)
        except json.JSONDecodeError:
            return int(reply.status), raw


def _http_post_json(url: str, body: Mapping[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def server_healthy(base_url: str) -> bool:
    url = base_url.rstrip("/")
    for endpoint in ("/health", "/v1/models"):
        try:
            status, _ = _http_get_json(f"{url}{endpoint}", timeout=5.0)
            if status == 200:
                return True
        except (urllib.error.URLError, OSError):
            continue
    return False


def discover_served_model_name(base_url: str, fallback: str) -> str:
    try:
        status, body = _http_get_json(f"{base_url.rstrip('/')}/v1/models", timeout=10.0)
        if status == 200 and isinstance(body, Mapping):
            data = body.get("data") or []
            if data and isinstance(data[0], Mapping) and data[0].get("id"):
                return str(data[0]["id"])
    except (urllib.error.URLError, OSError):
        pass
    return fallback


def build_local_vllm_serve_command(
    model: str,
    *,
    revision: Optional[str],
    port: int,
    served_model_name: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    max_num_batched_tokens: int = DEFAULT_MAX_NUM_BATCHED_TOKENS,
    reasoning_parser: Optional[str] = "gemma4",
) -> list[str]:
    cmd = [
        "vllm", "serve", model,
        "--port", str(port),
        "--served-model-name", served_model_name,
        "--dtype", "bfloat16",
        "--max-model-len", str(max_model_len),
        "--max-num-batched-tokens", str(max_num_batched_tokens),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--enable-prefix-caching",
    ]
    if revision:
        cmd.extend(["--revision", revision])
    if reasoning_parser:
        cmd.extend(["--reasoning-parser", reasoning_parser])
    return cmd


def start_local_vllm_server(
    model: str,
    *,
    revision: Optional[str],
    port: int,
    served_model_name: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    log_path: Path,
    startup_timeout: float = 420.0,
    max_num_batched_tokens: int = DEFAULT_MAX_NUM_BATCHED_TOKENS,
    reasoning_parser: Optional[str] = "gemma4",
    anonymous: bool = False,
) -> subprocess.Popen[str]:
    cmd = build_local_vllm_serve_command(
        model,
        revision=revision,
        port=port,
        served_model_name=served_model_name,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_batched_tokens=max_num_batched_tokens,
        reasoning_parser=reasoning_parser,
    )
    env = dict(os.environ)
    if anonymous:
        for secret_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
            env.pop(secret_key, None)
    env.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT, text=True, env=env)
    proc._edgethink_log = log_handle  # type: ignore[attr-defined]
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_handle.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            tail_txt = "\n".join(tail)
            if "401" in tail_txt or "403" in tail_txt or "gated" in tail_txt.lower():
                raise RuntimeError(
                    f"local vllm serve failed due to HF Hub auth/gating (anonymous={anonymous}): {tail[-6:]}"
                )
            raise RuntimeError(f"local vllm serve exited rc={proc.returncode}: {tail[-6:]}")
        if server_healthy(base_url):
            return proc
        time.sleep(2.0)
    stop_local_vllm_server(proc)
    raise RuntimeError(f"local vllm serve did not become healthy within {startup_timeout}s")


def stop_local_vllm_server(proc: Optional[subprocess.Popen[str]]) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    finally:
        log_handle = getattr(proc, "_edgethink_log", None)
        if log_handle is not None:
            try:
                log_handle.close()
            except Exception:  # noqa: BLE001
                pass


def _paired_prompt_bootstrap_pp(
    trained_records: Sequence[Mapping[str, Any]],
    base_records: Sequence[Mapping[str, Any]],
    verdict_key: str,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> Optional[dict[str, Any]]:
    by_t: dict[str, list[float]] = {}
    by_b: dict[str, list[float]] = {}
    for rec in trained_records:
        v = rec.get("verdict") or {}
        if v.get("gradable"):
            by_t.setdefault(str(rec["id"]), []).append(1.0 if v.get(verdict_key) else 0.0)
    for rec in base_records:
        v = rec.get("verdict") or {}
        if v.get("gradable"):
            by_b.setdefault(str(rec["id"]), []).append(1.0 if v.get(verdict_key) else 0.0)
    common = sorted(set(by_t) & set(by_b))
    if not common:
        return None
    diffs = [(sum(by_t[pid]) / len(by_t[pid])) - (sum(by_b[pid]) / len(by_b[pid])) for pid in common]
    n = len(diffs)
    point = sum(diffs) / n
    rng = random.Random(seed)
    draws = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return {
        "n_prompts": n,
        "delta_pp": round(100.0 * point, 2),
        "ci95_low_pp": round(100.0 * draws[int(0.025 * (n_resamples - 1))], 2),
        "ci95_high_pp": round(100.0 * draws[int(0.975 * (n_resamples - 1))], 2),
        "n_resamples": n_resamples,
    }


def _summarize_records(records: Sequence[Mapping[str, Any]], *, elapsed: Optional[float] = None) -> dict[str, Any]:
    gradable = [r for r in records if (r.get("verdict") or {}).get("gradable")]
    correct = sum(1 for r in gradable if r["verdict"].get("correct"))
    relaxed_correct = sum(1 for r in gradable if r["verdict"].get("relaxed_correct"))
    boxed_valid = sum(1 for r in gradable if r["verdict"].get("extracted") is not None)
    truncated = sum(1 for r in records if r.get("truncated"))
    total_comp = sum(int(r.get("completion_tokens") or 0) for r in records)
    lats = [float(r["wall_seconds"]) for r in records if r.get("wall_seconds") is not None]
    seeds = sorted({int(r.get("eval_seed", 0)) for r in records})
    per_seed_strict = {
        s: round(
            sum(1 for r in gradable if int(r.get("eval_seed", 0)) == s and r["verdict"].get("correct"))
            / max(1, sum(1 for r in gradable if int(r.get("eval_seed", 0)) == s)),
            4,
        )
        for s in seeds
    }
    per_seed_relaxed = {
        s: round(
            sum(1 for r in gradable if int(r.get("eval_seed", 0)) == s and r["verdict"].get("relaxed_correct"))
            / max(1, sum(1 for r in gradable if int(r.get("eval_seed", 0)) == s)),
            4,
        )
        for s in seeds
    }
    sn_strict_n = sum(
        1
        for r in gradable
        if r["verdict"].get("safe_numeric_sensitivity_strict", r["verdict"].get("correct"))
    )
    sn_relaxed_n = sum(
        1
        for r in gradable
        if r["verdict"].get("safe_numeric_sensitivity_relaxed", r["verdict"].get("relaxed_correct"))
    )
    sn_strict_rescued = sum(1 for r in gradable if r["verdict"].get("safe_numeric_sensitivity_rescued_strict"))
    sn_relaxed_rescued = sum(1 for r in gradable if r["verdict"].get("safe_numeric_sensitivity_rescued_relaxed"))
    out: dict[str, Any] = {
        "n_items": len(records),
        "n_prompts": len({str(r["id"]) for r in records}),
        "seeds": seeds,
        "n_gradable": len(gradable),
        "strict_correct": correct,
        "strict_accuracy": round(correct / len(gradable), 4) if gradable else None,
        "strict_per_seed": per_seed_strict,
        "relaxed_correct": relaxed_correct,
        "relaxed_accuracy": round(relaxed_correct / len(gradable), 4) if gradable else None,
        "relaxed_per_seed": per_seed_relaxed,
        "safe_numeric_sensitivity": {
            "strict_correct": sn_strict_n,
            "strict_accuracy": round(sn_strict_n / len(gradable), 4) if gradable else None,
            "relaxed_correct": sn_relaxed_n,
            "relaxed_accuracy": round(sn_relaxed_n / len(gradable), 4) if gradable else None,
            "strict_rescued_count": sn_strict_rescued,
            "relaxed_rescued_count": sn_relaxed_rescued,
            "note": (
                "Sensitivity diagnostic only (zero-eval AST-allowlisted safe numeric parser); "
                "original frozen SymPy strict/relaxed scores above remain primary and untouched."
            ),
        },
        "valid_format_rate": round(boxed_valid / len(gradable), 4) if gradable else None,
        "tokens_per_correct_strict": round(total_comp / correct, 2) if correct else None,
        "tokens_per_correct_relaxed": round(total_comp / relaxed_correct, 2) if relaxed_correct else None,
        "truncation_count": truncated,
        "truncation_rate": round(truncated / max(1, len(records)), 4),
        "total_completion_tokens": total_comp,
        "mean_completion_tokens": round(total_comp / max(1, len(records)), 1),
        "median_latency_seconds": round(_stats.median(lats), 3) if lats else None,
    }
    if elapsed is not None:
        out["wall_seconds"] = elapsed
    return out


def _render_canonical_math_prompt(item: Mapping[str, Any], tokenizer: Optional[Any]) -> str:
    from evaluation.prompting import math_messages  # noqa: PLC0415

    problem = str(item.get("problem") or item.get("question") or item.get("prompt") or "").strip()
    if not problem:
        raise ValueError(f"item {item.get('id')!r} has empty problem/question/prompt")
    messages = math_messages(problem)
    if tokenizer is not None:
        rendered = str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )
        validate_canonical_math_prompt(rendered, require_chat_template=True)
        return rendered
    return str(messages[0]["content"])


def evaluate_against_server(
    *,
    base_url: str,
    served_model_name: str,
    items: Sequence[Mapping[str, Any]],
    seed: int = 0,
    seeds: Optional[Sequence[int]] = None,
    max_tokens: int,
    concurrency: int,
    enable_thinking: bool = True,
    endpoint_mode: str = "chat",
    tokenizer: Optional[Any] = None,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    post_fn: Callable[[str, Mapping[str, Any]], dict[str, Any]] = _http_post_json,
) -> dict[str, Any]:
    """Evaluate all (seed, item) pairs concurrently against an OpenAI-compatible vLLM endpoint."""
    seed_list = list(seeds) if seeds is not None else [int(seed)]
    endpoint = (
        f"{base_url.rstrip('/')}/v1/completions"
        if endpoint_mode == "completions"
        else f"{base_url.rstrip('/')}/v1/chat/completions"
    )
    t0 = time.monotonic()
    work_items = [(s, idx, item) for s in seed_list for idx, item in enumerate(items)]

    def _one(entry: tuple[int, int, Mapping[str, Any]]) -> dict[str, Any]:
        eval_seed, idx, item = entry
        t_req = time.monotonic()
        if endpoint_mode == "completions":
            req_seed = int(eval_seed) * 1_000_003 + idx
            prompt_str = _render_canonical_math_prompt(item, tokenizer)
            eff_max_tok = int(max_tokens)
            if tokenizer is not None:
                p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
                room = int(max_model_len) - len(p_ids) - 16
                eff_max_tok = max(1, min(eff_max_tok, room))
            payload: dict[str, Any] = {
                "model": served_model_name,
                "prompt": prompt_str,
                "max_tokens": eff_max_tok,
                "seed": req_seed,
                "skip_special_tokens": False,
                "add_special_tokens": False,
                **DEFAULT_SAMPLING,
            }
            resp = post_fn(endpoint, payload)
            req_s = round(time.monotonic() - t_req, 3)
            choice = resp["choices"][0]
            usage = resp.get("usage") or {}
            raw_text = str(choice.get("text") or "")
            verdict = grade_response(item, raw_text, reasoning_text="", require_mode_compliant=True)
            content_text = raw_text
            reasoning_chars = 0
        else:
            req_seed = int(eval_seed) + idx
            prompt_text = build_user_prompt(item)
            payload = {
                "model": served_model_name,
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": int(max_tokens),
                "seed": req_seed,
                "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
                **DEFAULT_SAMPLING,
            }
            resp = post_fn(endpoint, payload)
            req_s = round(time.monotonic() - t_req, 3)
            choice = resp["choices"][0]
            msg = choice.get("message") or {}
            usage = resp.get("usage") or {}
            reasoning_text = str(
                msg.get("reasoning") if msg.get("reasoning") is not None else (msg.get("reasoning_content") or "")
            )
            content_text = str(msg.get("content") or "")
            reasoning_chars = len(reasoning_text)
            verdict = grade_response(item, content_text, reasoning_text=reasoning_text)

        rec: dict[str, Any] = {
            "id": str(item.get("id") or f"item-{idx}"),
            "eval_seed": int(eval_seed),
            "seed": req_seed,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "finish_reason": choice.get("finish_reason"),
            "truncated": choice.get("finish_reason") == "length",
            "wall_seconds": req_s,
            "reasoning_chars": reasoning_chars,
            "content_text": content_text,
            "verdict": verdict,
        }
        if item.get("suite"):
            rec["suite"] = str(item["suite"])
        return rec

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        records = list(pool.map(_one, work_items))

    elapsed = round(time.monotonic() - t0, 2)
    summary = _summarize_records(records, elapsed=elapsed)
    suites_present = sorted({str(r["suite"]) for r in records if r.get("suite")})
    if suites_present:
        by_suite = {s: _summarize_records([r for r in records if r.get("suite") == s]) for s in suites_present}
        aime_recs = [r for r in records if str(r.get("suite") or "").startswith("aime_")]
        if aime_recs:
            by_suite["aime_2024_2026_combined"] = _summarize_records(aime_recs)
        summary["by_suite"] = by_suite
    summary["records"] = records
    return summary


def evaluate_one_model(
    *,
    label: str,
    model: str,
    revision: Optional[str],
    items: Sequence[Mapping[str, Any]],
    out_dir: Path,
    server_url: Optional[str],
    served_model_name: Optional[str],
    port: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    seed: int = 0,
    seeds: Optional[Sequence[int]] = None,
    max_tokens: int,
    concurrency: int,
    reasoning_parser: Optional[str],
    max_num_batched_tokens: int = DEFAULT_MAX_NUM_BATCHED_TOKENS,
    anonymous: bool = False,
    endpoint_mode: str = "chat",
    tokenizer: Optional[Any] = None,
    start_server_fn: Callable[..., subprocess.Popen[str]] = start_local_vllm_server,
    stop_server_fn: Callable[[Optional[subprocess.Popen[str]]], None] = stop_local_vllm_server,
    post_fn: Callable[[str, Mapping[str, Any]], dict[str, Any]] = _http_post_json,
) -> dict[str, Any]:
    """Run evaluation on one model via external ``VLLM_SERVER_URL`` or automatic local ``vllm serve``."""
    proc: Optional[subprocess.Popen[str]] = None
    startup_seconds = 0.0
    vllm_cmd: Optional[list[str]] = None
    eff_reasoning_parser = None if endpoint_mode == "completions" else reasoning_parser
    if server_url:
        mode = "external_vllm_server_url"
        base_url = server_url.rstrip("/")
        if not server_healthy(base_url):
            raise RuntimeError(f"external VLLM_SERVER_URL {base_url!r} did not pass /health or /v1/models check")
        resolved_name = served_model_name or discover_served_model_name(base_url, model)
    else:
        mode = "local_vllm_serve"
        base_url = f"http://127.0.0.1:{port}"
        resolved_name = served_model_name or DEFAULT_SERVED_NAME
        vllm_cmd = build_local_vllm_serve_command(
            model,
            revision=revision,
            port=port,
            served_model_name=resolved_name,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_batched_tokens=max_num_batched_tokens,
            reasoning_parser=eff_reasoning_parser,
        )
        t_srv = time.monotonic()
        srv_kwargs: dict[str, Any] = {
            "revision": revision,
            "port": port,
            "served_model_name": resolved_name,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "log_path": out_dir / f"vllm_{label}.log",
            "reasoning_parser": eff_reasoning_parser,
        }
        if start_server_fn is start_local_vllm_server:
            srv_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
            srv_kwargs["anonymous"] = anonymous
        proc = start_server_fn(model, **srv_kwargs)
        startup_seconds = round(time.monotonic() - t_srv, 2)

    loaded_tok = tokenizer
    if endpoint_mode == "completions" and loaded_tok is None:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok_kwargs: dict[str, Any] = {"revision": revision}
        if anonymous:
            tok_kwargs["token"] = False
        loaded_tok = AutoTokenizer.from_pretrained(model, **tok_kwargs)

    try:
        res = evaluate_against_server(
            base_url=base_url,
            served_model_name=resolved_name,
            items=items,
            seed=seed,
            seeds=seeds,
            max_tokens=max_tokens,
            concurrency=concurrency,
            endpoint_mode=endpoint_mode,
            tokenizer=loaded_tok,
            max_model_len=max_model_len,
            post_fn=post_fn,
        )
    finally:
        stop_server_fn(proc)

    preds_path = out_dir / f"predictions_{label}.jsonl"
    with open(preds_path, "w", encoding="utf-8", newline="\n") as fh:
        for rec in res["records"]:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {k: v for k, v in res.items() if k != "records"}
    summary |= {
        "label": label,
        "model": model,
        "revision": revision,
        "endpoint_mode": endpoint_mode,
        "server_mode": mode,
        "server_url": base_url,
        "served_model_name": resolved_name,
        "vllm_serve_command": vllm_cmd,
        "server_startup_seconds": startup_seconds,
        "predictions_file": str(preds_path),
    }
    return summary


def build_reproduction_spec(
    *,
    suite: str = "math590_public",
    base_model: str = DEFAULT_BASE_MODEL,
    base_revision: str = DEFAULT_BASE_REVISION,
    trained_model: str = DEFAULT_TRAINED_MODEL,
    trained_revision: str = DEFAULT_TRAINED_REVISION,
    seeds: Sequence[int] = (0,),
    port: int = DEFAULT_PORT,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    max_num_batched_tokens: int = DEFAULT_MAX_NUM_BATCHED_TOKENS,
    gpu_memory_utilization: float = 0.85,
    concurrency: int = DEFAULT_MATH590_CONCURRENCY,
) -> dict[str, Any]:
    """Return the exact anonymous reproduction launch spec (container, hardware, vLLM commands, expected wall time)."""
    seeds_str = ",".join(str(s) for s in seeds)
    n_seeds = len(seeds)
    ep = "completions" if suite in ("math590_public", "math500_public") else "chat"
    rparser = None if ep == "completions" else "gemma4"
    base_vllm = build_local_vllm_serve_command(
        base_model,
        revision=base_revision,
        port=port,
        served_model_name=DEFAULT_SERVED_NAME,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_batched_tokens=max_num_batched_tokens,
        reasoning_parser=rparser,
    )
    trained_vllm = build_local_vllm_serve_command(
        trained_model,
        revision=trained_revision,
        port=port,
        served_model_name=DEFAULT_SERVED_NAME,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_batched_tokens=max_num_batched_tokens,
        reasoning_parser=rparser,
    )
    if suite == "math590_public":
        est_min_paired = round(8.2 + 9.9 * n_seeds, 1)
        est_min_single = round(4.2 + 4.7 * n_seeds, 1)
        suite_role = "primary_590_public_math"
        eval_ds = PUBLIC_MATH590_SUITES
    elif suite == "math500_public":
        est_min_paired = round(8.2 + 8.0 * n_seeds, 1)
        est_min_single = round(4.2 + 3.8 * n_seeds, 1)
        suite_role = "public_math500_only"
        eval_ds = {"math500": PUBLIC_MATH590_SUITES["math500"]}
    else:
        est_min_paired = round(6.5 + 1.0 * n_seeds, 1)
        est_min_single = round(3.3 + 0.5 * n_seeds, 1)
        suite_role = "secondary_60_item_smoke_check"
        eval_ds = {
            "smoke_math_60": {
                "repo_id": DEFAULT_SMOKE60_DATASET,
                "revision": DEFAULT_SMOKE60_REVISION,
                "filename": DEFAULT_SMOKE60_FILE,
                "n_items": 60,
            }
        }
    return {
        "schema": "edgethink.reproduce_eval_launch_spec.v2",
        "suite": suite,
        "suite_role": suite_role,
        "container_image": DEFAULT_CONTAINER_IMAGE,
        "hardware_requirements": {
            "gpu_type": "RTX 6000 PRO",
            "gpus": 1,
            "minimum_vram_gb_paired": 24,
            "architecture": "NVIDIA Hopper/Blackwell (SM90/SM100/SM120)",
            "additional_pip_packages": 0,
            "anonymous_no_credentials": True,
        },
        "pinned_models": {
            "base": {"repo_id": base_model, "revision": base_revision},
            "trained": {
                "repo_id": trained_model,
                "revision": trained_revision,
                "expected_model_safetensors_sha256": DEFAULT_TRAINED_SAFETENSORS_SHA256,
            },
        },
        "eval_datasets": eval_ds,
        "archived_sealed_equivalence_disclosure": ARCHIVED_SEALED_EQUIVALENCE_DISCLOSURE,
        "decoding_and_template": {
            "chat_template": "canonical_gemma4_apply_chat_template(enable_thinking=True)",
            "endpoint_mode": ep,
            "sampling": DEFAULT_SAMPLING,
            "max_tokens": DEFAULT_MAX_TOKENS,
            "max_model_len": max_model_len,
            "max_num_batched_tokens": max_num_batched_tokens,
            "concurrency": concurrency,
            "seeds": list(seeds),
            "grading": [
                "strict_boxed_sympy_frozen_primary",
                "relaxed_unboxed_diagnostic_frozen",
                "safe_numeric_ast_sensitivity_separately_labeled",
            ],
        },
        "vllm_serve_commands": {
            "base": base_vllm,
            "trained": trained_vllm,
        },
        "estimated_runtime_minutes_rtx_pro_6000": {
            "paired_base_and_trained": est_min_paired,
            "single_model": est_min_single,
            "within_30min_competition_budget": est_min_paired <= 30.0,
        },
        "one_command_paired_default_1seed": (
            "env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME=/tmp/edgethink_empty_hf "
            "python3 scripts/edgethink/reproduce_eval.py "
            f"--suite {suite} --base-model {base_model} --base-revision {base_revision} "
            f"--trained-model {trained_model} --trained-revision {trained_revision} "
            f"--seeds {seeds_str} --concurrency {concurrency} --anonymous "
            "--out-dir /tmp/edgethink_eval_out --report_to=none"
        ),
        "one_command_optional_3seed": (
            "env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME=/tmp/edgethink_empty_hf "
            "python3 scripts/edgethink/reproduce_eval.py "
            f"--suite {suite} --base-model {base_model} --base-revision {base_revision} "
            f"--trained-model {trained_model} --trained-revision {trained_revision} "
            f"--seeds 0,1,2 --concurrency {concurrency} --anonymous "
            "--out-dir /tmp/edgethink_eval_3seed_out --report_to=none"
        ),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EdgeThink standalone evaluation reproduction harness.")
    p.add_argument(
        "--suite",
        choices=("math590_public", "math500_public", "smoke_math_60"),
        default=None,
        help="Built-in public evaluation suite: 'math590_public' (primary 590-item MATH-500 + AIME 2024-2026), "
        "'math500_public' (pinned 500-item HuggingFaceH4/MATH-500), or 'smoke_math_60' (retained 60-item smoke check).",
    )
    p.add_argument("--print-launch-spec", action="store_true", help="Print exact container/vLLM/hardware launch spec and exit ($0.00).")
    p.add_argument("--model", default=None, help="Single model Hub ID or local path (finetune.eval_command mode).")
    p.add_argument("--revision", default=None, help="Optional Hub revision for --model.")
    p.add_argument("--base-model", default=None, help="Base model Hub ID or local path (side-by-side mode).")
    p.add_argument("--base-revision", default=None, help="Optional Hub revision for --base-model.")
    p.add_argument("--trained-model", default=None, help="Trained model Hub ID or local path (side-by-side mode).")
    p.add_argument("--trained-revision", default=None, help="Optional Hub revision for --trained-model.")
    p.add_argument("--eval-file", default=None, help="Path to local non-sealed evaluation JSONL.")
    p.add_argument("--eval-dataset", default=None, help="Public HF dataset repo ID holding the eval JSONL.")
    p.add_argument("--eval-dataset-file", default="dev_math.jsonl", help="Filename inside --eval-dataset.")
    p.add_argument("--eval-dataset-revision", default=None, help="Optional revision for --eval-dataset.")
    p.add_argument("--smoke-limit", type=int, default=None, help="Optional cap on number of eval items (smoke mode).")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory strictly OUTSIDE the repository tree.")
    p.add_argument("--server-url", default=None, help="External vLLM base URL (defaults to VLLM_SERVER_URL env var).")
    p.add_argument("--served-model-name", default=None, help="Override served model name sent in OpenAI requests.")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help="Local vllm serve port when VLLM_SERVER_URL is unset.")
    p.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    p.add_argument("--max-num-batched-tokens", type=int, default=DEFAULT_MAX_NUM_BATCHED_TOKENS)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--concurrency", type=int, default=None, help="Concurrent requests (default: 64 for math590_public, 8 otherwise).")
    p.add_argument(
        "--seeds",
        nargs="+",
        default=None,
        help="Decoding seeds: accepts either comma-separated ('0,1,2') or space-separated ('0 1 2'); default '0'.",
    )
    p.add_argument("--seed", type=int, default=None, help="Legacy single decoding seed alias (prefer --seeds).")
    p.add_argument(
        "--endpoint-mode",
        choices=("completions", "chat"),
        default=None,
        help="vLLM OpenAI endpoint (default: 'completions' with canonical Gemma-4 template for math590_public; 'chat' otherwise).",
    )
    p.add_argument("--reasoning-parser", default="gemma4", help="vLLM reasoning parser for chat mode (empty string to disable).")
    p.add_argument("--anonymous", action="store_true", help="Force token=False and unset HF auth tokens for clean unauthenticated repro.")
    p.add_argument("--report_to", default="none", help="Logging integration; must be 'none' (no external uploads).")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if str(args.report_to).lower() != "none":
        raise ValueError(f"--report_to must be 'none' for credential-free reproduction, got {args.report_to!r}")

    seeds = parse_seeds(args.seeds, args.seed)
    suite = args.suite
    concurrency = int(args.concurrency) if args.concurrency is not None else (
        DEFAULT_MATH590_CONCURRENCY if suite in ("math590_public", "math500_public") else DEFAULT_CONCURRENCY
    )
    endpoint_mode = args.endpoint_mode or ("completions" if suite in ("math590_public", "math500_public") else "chat")

    if args.print_launch_spec:
        spec = build_reproduction_spec(
            suite=suite or "math590_public",
            base_model=args.base_model or DEFAULT_BASE_MODEL,
            base_revision=args.base_revision or DEFAULT_BASE_REVISION,
            trained_model=args.trained_model or DEFAULT_TRAINED_MODEL,
            trained_revision=args.trained_revision or DEFAULT_TRAINED_REVISION,
            seeds=seeds,
            port=args.port,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            concurrency=concurrency,
        )
        print(json.dumps(spec, indent=2), flush=True)
        return 0

    out_dir = validate_out_dir(Path(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    server_url = args.server_url or os.environ.get("VLLM_SERVER_URL") or None
    reasoning_parser = args.reasoning_parser or None

    paired = bool(args.base_model or args.trained_model)
    if paired and args.model:
        raise ValueError("pass either --model OR (--base-model and --trained-model), not both")
    if paired:
        if not (args.base_model and args.trained_model):
            raise ValueError("side-by-side mode requires both --base-model and --trained-model")
        if server_url:
            raise ValueError("external VLLM_SERVER_URL serves one model; use single --model mode or unset VLLM_SERVER_URL")
        targets = [
            ("base", args.base_model, args.base_revision),
            ("trained", args.trained_model, args.trained_revision),
        ]
    else:
        if not args.model:
            raise ValueError("pass --model <id-or-path> or --base-model/--trained-model")
        targets = [("model", args.model, args.revision)]

    suite_manifest: Optional[dict[str, Any]] = None
    if suite in ("math590_public", "math500_public") and args.eval_file is None and args.eval_dataset is None:
        from evaluation.parsing import require_locked_math_grader  # noqa: PLC0415

        require_locked_math_grader()
        selected_suites = ("math500",) if suite == "math500_public" else ("math500", "aime_2024", "aime_2025", "aime_2026")
        items, suite_manifest = load_public_math590_suite(
            suites=selected_suites,
            smoke_limit=args.smoke_limit,
            anonymous=bool(args.anonymous),
        )
    else:
        items = load_eval_items(
            eval_file=Path(args.eval_file) if args.eval_file else None,
            eval_dataset=args.eval_dataset,
            eval_dataset_file=args.eval_dataset_file,
            eval_dataset_revision=args.eval_dataset_revision,
            suite=suite,
            smoke_limit=args.smoke_limit,
            anonymous=bool(args.anonymous),
        )

    started = time.monotonic()
    results: dict[str, Any] = {}
    records_by_label: dict[str, list[dict[str, Any]]] = {}
    for label, model_ref, rev in targets:
        res = evaluate_one_model(
            label=label,
            model=model_ref,
            revision=rev,
            items=items,
            out_dir=out_dir,
            server_url=server_url,
            served_model_name=args.served_model_name,
            port=args.port,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            seed=seeds[0],
            seeds=seeds,
            max_tokens=args.max_tokens,
            concurrency=concurrency,
            reasoning_parser=reasoning_parser,
            max_num_batched_tokens=args.max_num_batched_tokens,
            anonymous=bool(args.anonymous),
            endpoint_mode=endpoint_mode,
        )
        results[label] = res
        preds_fp = Path(res["predictions_file"])
        if preds_fp.is_file():
            records_by_label[label] = [
                json.loads(ln) for ln in preds_fp.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]

    eval_source = suite or str(args.eval_file or args.eval_dataset)
    summary: dict[str, Any] = {
        "schema": "edgethink.reproduce_eval.v2",
        "suite": suite,
        "report_to": "none",
        "anonymous": bool(args.anonymous),
        "container_image": DEFAULT_CONTAINER_IMAGE,
        "hardware_requirement": DEFAULT_HARDWARE_REQUIREMENT,
        "endpoint_mode": endpoint_mode,
        "concurrency": concurrency,
        "seed": seeds[0],
        "seeds": seeds,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "sampling": DEFAULT_SAMPLING,
        "eval_source": eval_source,
        "n_prompts": len(items),
        "n_items": len(items) * len(seeds),
        "out_dir": str(out_dir),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "results": results,
    }
    if suite_manifest is not None:
        summary["suite_manifest"] = suite_manifest
    if paired and results["base"]["strict_accuracy"] is not None and results["trained"]["strict_accuracy"] is not None:
        summary["delta_trained_minus_base_pp"] = round(
            (results["trained"]["strict_accuracy"] - results["base"]["strict_accuracy"]) * 100.0, 2
        )
    if paired and results["base"]["relaxed_accuracy"] is not None and results["trained"]["relaxed_accuracy"] is not None:
        summary["delta_relaxed_trained_minus_base_pp"] = round(
            (results["trained"]["relaxed_accuracy"] - results["base"]["relaxed_accuracy"]) * 100.0, 2
        )
    if paired and "base" in records_by_label and "trained" in records_by_label:
        summary["paired_bootstrap_strict"] = _paired_prompt_bootstrap_pp(
            records_by_label["trained"], records_by_label["base"], "correct"
        )
        summary["paired_bootstrap_relaxed"] = _paired_prompt_bootstrap_pp(
            records_by_label["trained"], records_by_label["base"], "relaxed_correct"
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
