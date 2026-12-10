"""Rights-aware public Hugging Face dataset release & hash-verified pointer bundler.

Prepares a clean, checksum-verified staging directory OUTSIDE the git repository for
uploading to ``johannn05/edgethink-gemma4-e4b-datasets`` while enforcing source-specific
redistribution rights, quarantining scraped NuminaMath human solutions, and blocking any
sealed benchmark or owner-isolated Final-300 file from ever entering a public bundle.

Modes:
- ``pointer`` (RECOMMENDED default):
    * Directly includes permissive-license text (Tulu-3 ODC-By 1.0, Hermes Apache-2.0,
      UltraChat MIT, Nemotron-Science-v1 CC BY 4.0, original Cal-72 & style_controlled_math_60,
      and locally generated Gemma-4 / Pilot B1 assistant traces).
    * Replaces third-party competition-problem prompt text (DeepScaleR-Preview-Dataset &
      OpenR1-Math-220k / NuminaMath-1.5) with deterministic hash-verified reconstruction
      pointers (``upstream_repo``, ``pinned_revision``, ``row_key``, ``prompt_sha256``).
    * Permanently strips ``reference_solution`` from all OpenR1/NuminaMath rows.
- ``full``:
    * Includes prompt text for DeepScaleR/OpenR1 ONLY if explicitly selected by the owner,
      while STILL permanently stripping ``reference_solution`` (quarantined NuminaMath human
      solutions are NEVER emitted in any mode).

Also provides deterministic ``reconstruct_pointer_rows`` with per-row SHA-256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import reproduce_eval as repro  # noqa: E402

DEEPSCALER_UPSTREAM = {
    "repo_id": "agentica-org/DeepScaleR-Preview-Dataset",
    "revision": "b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29",
    "filename": "deepscaler.json",
    "upstream_file_sha256": "4e9e7b18248d982b4498a54a6bdb37b1bb653cf5f77bc309fa67a6c2533c8ba4",
}

OPENR1_UPSTREAM = {
    "repo_id": "open-r1/OpenR1-Math-220k",
    "revision": "e4e141ec9dea9f8326f4d347be56105859b2bd68",
    "config": "default",
    "split": "train",
}

FORBIDDEN_PATH_TOKENS = (
    "reference/",
    "reference\\",
    "math500",
    "aime_2024",
    "aime_2025",
    "aime_2026",
    "final300",
    "final_300",
)

_SFT_MATH_IDX_RE = re.compile(r"train_math/(\d+)/")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_path_allowed_for_public_dataset(path: Path) -> None:
    """Refuse sealed benchmarks, reference/ files, and owner-isolated Final-300 files."""
    norm = str(path).replace("\\", "/").lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok.replace("\\", "/") in norm:
            raise RuntimeError(f"REFUSED: forbidden sealed/isolated path cannot be bundled: {path}")


def _make_deepscaler_pointer(prompt_text: str, *, source_key: Any, role: str = "user") -> dict[str, Any]:
    return {
        "redistribution_mode": "hash_verified_reconstruction_pointer",
        "reason": "third_party_competition_problem_provenance_pointer",
        "upstream_repo": DEEPSCALER_UPSTREAM["repo_id"],
        "pinned_revision": DEEPSCALER_UPSTREAM["revision"],
        "upstream_filename": DEEPSCALER_UPSTREAM["filename"],
        "upstream_file_sha256": DEEPSCALER_UPSTREAM["upstream_file_sha256"],
        "source_key": str(source_key),
        "role": role,
        "prompt_sha256": sha256_text(prompt_text),
        "prompt_chars": len(prompt_text),
    }


def _make_openr1_pointer(
    prompt_text: str,
    *,
    row_id: str,
    row_identity: Optional[Mapping[str, Any]] = None,
    normalized_sha: Optional[str] = None,
) -> dict[str, Any]:
    return {
        "redistribution_mode": "hash_verified_reconstruction_pointer",
        "reason": "openr1_numinamath15_third_party_problem_pointer_human_solution_quarantined",
        "upstream_repo": OPENR1_UPSTREAM["repo_id"],
        "pinned_revision": OPENR1_UPSTREAM["revision"],
        "upstream_config": OPENR1_UPSTREAM["config"],
        "upstream_split": OPENR1_UPSTREAM["split"],
        "row_id": str(row_id),
        "row_identity": dict(row_identity) if row_identity else None,
        "prompt_sha256": sha256_text(prompt_text),
        "normalized_text_sha256": normalized_sha,
        "prompt_chars": len(prompt_text),
    }


def sanitize_validation_160_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: str = "pointer",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Strip quarantined NuminaMath human solutions unconditionally; pointer-replace OpenR1 prompts in pointer mode."""
    if mode not in ("pointer", "full"):
        raise ValueError(f"mode must be 'pointer' or 'full', got {mode!r}")
    out: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for row in rows:
        item = dict(row)
        src = str(item.get("source") or "")
        # ALWAYS remove scraped NuminaMath human solutions regardless of mode!
        if "reference_solution" in item:
            item.pop("reference_solution", None)
            stats["quarantined_reference_solutions_stripped"] += 1

        if src == "openr1_math":
            stats["openr1_math_rows"] += 1
            if mode == "pointer":
                prob = str(item.pop("problem", "") or "")
                item.pop("raw_text", None)
                prov = item.get("provenance") or {}
                item["problem_pointer"] = _make_openr1_pointer(
                    prob,
                    row_id=str(item.get("id") or ""),
                    row_identity=prov.get("row_identity") if isinstance(prov, Mapping) else None,
                    normalized_sha=item.get("normalized_text_sha256"),
                )
                stats["pointer_replaced_rows"] += 1
            else:
                stats["direct_text_rows"] += 1
        else:
            stats["permissive_direct_rows"] += 1
            stats["direct_text_rows"] += 1
        out.append(item)
    return out, dict(stats)


def sanitize_dev_math_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: str = "pointer",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Process dev_math.jsonl (DeepScaleR-derived) into direct or hash-verified pointer records."""
    if mode not in ("pointer", "full"):
        raise ValueError(f"mode must be 'pointer' or 'full', got {mode!r}")
    out: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for row in rows:
        item = dict(row)
        if mode == "pointer":
            prob = str(item.pop("problem", "") or "")
            item["problem_pointer"] = _make_deepscaler_pointer(
                prob, source_key=item.get("source_key") or item.get("id") or ""
            )
            stats["pointer_replaced_rows"] += 1
        else:
            stats["direct_text_rows"] += 1
        out.append(item)
    return out, dict(stats)


def sanitize_eval_80_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: str = "pointer",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Process eval_80_tasks.jsonl: direct for Nemotron CC BY 4.0 STEM, pointer for OpenR1 math."""
    if mode not in ("pointer", "full"):
        raise ValueError(f"mode must be 'pointer' or 'full', got {mode!r}")
    out: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for row in rows:
        item = dict(row)
        rid = str(item.get("id") or "")
        if "openr1_math" in rid:
            stats["openr1_math_rows"] += 1
            if mode == "pointer":
                prob = str(item.pop("problem", "") or "")
                uuid_part = rid.rsplit("/", 1)[-1]
                item["problem_pointer"] = _make_openr1_pointer(
                    prob, row_id=rid, row_identity={"uuid": uuid_part}
                )
                stats["pointer_replaced_rows"] += 1
            else:
                stats["direct_text_rows"] += 1
        else:
            stats["permissive_direct_rows"] += 1
            stats["direct_text_rows"] += 1
        out.append(item)
    return out, dict(stats)


def sanitize_sft_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: str = "pointer",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Process shortest_natural_sft rows: keep all permissive prompts & locally generated assistant traces;
    replace DeepScaleR math user prompts with hash-verified pointers in ``pointer`` mode."""
    if mode not in ("pointer", "full"):
        raise ValueError(f"mode must be 'pointer' or 'full', got {mode!r}")
    out: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for row in rows:
        item = dict(row)
        cat = str(item.get("category") or "")
        msgs_raw = item.get("messages")
        msgs = json.loads(msgs_raw) if isinstance(msgs_raw, str) else list(msgs_raw or [])
        if cat == "math" and mode == "pointer":
            m_idx = _SFT_MATH_IDX_RE.search(str(item.get("id") or ""))
            src_idx = m_idx.group(1) if m_idx else str(item.get("id") or "")
            new_msgs = []
            for m in msgs:
                md = dict(m)
                if md.get("role") == "user":
                    utxt = str(md.get("content") or "")
                    md["content"] = None
                    md["prompt_pointer"] = _make_deepscaler_pointer(utxt, source_key=src_idx, role="user")
                new_msgs.append(md)
            item["messages"] = new_msgs
            stats["pointer_replaced_math_rows"] += 1
        else:
            item["messages"] = msgs
            stats["direct_text_rows"] += 1
        if isinstance(item.get("tools"), str):
            try:
                item["tools"] = json.loads(item["tools"])
            except json.JSONDecodeError:
                pass
        out.append(item)
    return out, dict(stats)


def reconstruct_pointer_rows(
    pointer_rows: Sequence[Mapping[str, Any]],
    upstream_text_by_key: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Reconstruct exact prompt text from hash-verified pointer rows and fail loud on any SHA-256 mismatch."""
    rebuilt: list[dict[str, Any]] = []
    for idx, row in enumerate(pointer_rows):
        item = dict(row)
        # Case A: eval item with top-level problem_pointer
        if "problem_pointer" in item:
            ptr = item.pop("problem_pointer")
            key = str(ptr.get("source_key") or ptr.get("row_id") or "")
            if key not in upstream_text_by_key:
                raise KeyError(f"row[{idx}]: missing upstream text for pointer key {key!r}")
            txt = str(upstream_text_by_key[key])
            got_sha = sha256_text(txt)
            if got_sha != ptr["prompt_sha256"]:
                raise ValueError(
                    f"row[{idx}] ({key}): reconstructed prompt SHA-256 {got_sha} != expected {ptr['prompt_sha256']}"
                )
            item["problem"] = txt
            rebuilt.append(item)
            continue

        # Case B: SFT item with messages[].prompt_pointer
        if isinstance(item.get("messages"), list):
            new_msgs = []
            for m in item["messages"]:
                md = dict(m)
                if "prompt_pointer" in md:
                    ptr = md.pop("prompt_pointer")
                    key = str(ptr.get("source_key") or "")
                    if key not in upstream_text_by_key:
                        raise KeyError(f"row[{idx}]: missing upstream text for SFT pointer key {key!r}")
                    txt = str(upstream_text_by_key[key])
                    got_sha = sha256_text(txt)
                    if got_sha != ptr["prompt_sha256"]:
                        raise ValueError(
                            f"row[{idx}] ({key}): reconstructed SFT prompt SHA-256 {got_sha} != expected {ptr['prompt_sha256']}"
                        )
                    md["content"] = txt
                new_msgs.append(md)
            item["messages"] = new_msgs
        rebuilt.append(item)
    return rebuilt


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return {
        "rows": len(rows),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def build_release_bundle(
    *,
    repo_root: Path = REPO_ROOT,
    out_dir: Path,
    mode: str = "pointer",
) -> dict[str, Any]:
    """Assemble verified public HF dataset release staging folder strictly outside the repo tree."""
    target = repro.validate_out_dir(out_dir)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    manifest_files: dict[str, Any] = {}
    rights_summary: dict[str, Any] = {}

    # 1. Copy dataset card & split/mix checksum manifests
    for rel_src, rel_dst in (
        ("docs/release_drafts/HF_DATASET_CARD_DRAFT.md", "README.md"),
        ("manifests/dataset_splits_sha256.json", "manifests/dataset_splits_sha256.json"),
        ("manifests/training_mix_sha256.json", "manifests/training_mix_sha256.json"),
    ):
        src_p = repo_root / rel_src
        if src_p.is_file():
            assert_path_allowed_for_public_dataset(src_p)
            dst_p = target / rel_dst
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_p, dst_p)
            manifest_files[rel_dst] = {"bytes": dst_p.stat().st_size, "sha256": sha256_file(dst_p)}

    # 2. shortest_natural_sft (HF Arrow dataset -> JSONL splits with rights-aware math prompt handling)
    sft_dir = repo_root / "artifacts/sft_efficiency_20a/shortest_natural_sft/dataset"
    if sft_dir.is_dir():
        assert_path_allowed_for_public_dataset(sft_dir)
        from datasets import load_from_disk  # noqa: PLC0415

        ds = load_from_disk(str(sft_dir))
        for split_name in ("train", "test"):
            if split_name not in ds:
                continue
            rows_in = [dict(r) for r in ds[split_name]]
            rows_out, st = sanitize_sft_rows(rows_in, mode=mode)
            rel_dst = f"shortest_natural_sft/{split_name}.jsonl"
            manifest_files[rel_dst] = _write_jsonl(target / rel_dst, rows_out)
            rights_summary[rel_dst] = st

    # 3. Evaluation suites (non-sealed ONLY!)
    eval_specs = (
        ("artifacts/retention_suites/dev_math.jsonl", "eval/dev_math.jsonl", sanitize_dev_math_rows),
        ("artifacts/verified_solver/eval_80_tasks.jsonl", "eval/eval_80_tasks.jsonl", sanitize_eval_80_rows),
        ("artifacts/wave_g2/validation_160_v2.jsonl", "eval/validation_160_v2.jsonl", sanitize_validation_160_rows),
    )
    for rel_src, rel_dst, fn in eval_specs:
        src_p = repo_root / rel_src
        if not src_p.is_file():
            continue
        assert_path_allowed_for_public_dataset(src_p)
        raw_rows = [json.loads(ln) for ln in src_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows_out, st = fn(raw_rows, mode=mode)
        manifest_files[rel_dst] = _write_jsonl(target / rel_dst, rows_out)
        rights_summary[rel_dst] = st

    # 4. 100% original EdgeThink synthetic suites (Apache-2.0)
    for rel_src, rel_dst in (
        ("artifacts/predictive_compression/style_controlled_math_60.jsonl", "eval/style_controlled_math_60.jsonl"),
        ("artifacts/edgethink_eval/cal72_dev.jsonl", "eval/cal72_dev.jsonl"),
    ):
        src_p = repo_root / rel_src
        if not src_p.is_file():
            continue
        assert_path_allowed_for_public_dataset(src_p)
        dst_p = target / rel_dst
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
        manifest_files[rel_dst] = {"bytes": dst_p.stat().st_size, "sha256": sha256_file(dst_p)}
        rights_summary[rel_dst] = {"original_apache2_direct_copy": 1}

    # 5. Write SHA256SUMS & RELEASE_MANIFEST.json
    sums_lines = [f"{info['sha256']}  {rel}" for rel, info in sorted(manifest_files.items())]
    (target / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="ascii")

    release_manifest = {
        "schema": "edgethink.dataset_release_bundle.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "sealed_benchmarks_excluded": True,
        "final300_gold_excluded": True,
        "numinamath_human_solutions_quarantined_stripped": True,
        "out_dir": str(target),
        "files": manifest_files,
        "rights_summary": rights_summary,
    }
    (target / "RELEASE_MANIFEST.json").write_text(json.dumps(release_manifest, indent=2) + "\n", encoding="utf-8")
    return release_manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Rights-aware public HF dataset release bundler.")
    p.add_argument("--mode", choices=("pointer", "full"), default="pointer")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT.parent / "edgethink_public_dataset_stage",
        help="Output staging directory strictly outside git repo.",
    )
    p.add_argument("--dry-run", action="store_true", help="Inspect source files & counts without writing staging bundle.")
    args = p.parse_args(argv)

    if args.dry_run:
        found = {}
        for rel in (
            "artifacts/sft_efficiency_20a/shortest_natural_sft/dataset",
            "artifacts/retention_suites/dev_math.jsonl",
            "artifacts/verified_solver/eval_80_tasks.jsonl",
            "artifacts/predictive_compression/style_controlled_math_60.jsonl",
            "artifacts/wave_g2/validation_160_v2.jsonl",
            "artifacts/edgethink_eval/cal72_dev.jsonl",
        ):
            fp = REPO_ROOT / rel
            found[rel] = fp.exists()
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "mode": args.mode,
                    "out_dir": str(repro.validate_out_dir(args.out_dir)),
                    "sources_present": found,
                    "sealed_excluded": True,
                    "numinamath_human_solutions_stripped_in_all_modes": True,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    rep = build_release_bundle(out_dir=args.out_dir, mode=args.mode)
    print(json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
