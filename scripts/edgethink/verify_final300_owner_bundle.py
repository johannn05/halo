"""Owner-only zero-disclosure verifier for locally generated Final-300 bundles.

Run locally on the owner's workstation strictly AFTER committing/pushing the immutable
pre-reveal freeze manifest (`configs/edgethink/plan_b_final300_freeze_manifest.json`)
and generating Final-300 outside git via `edgethink_eval_suite.py generate-final`.

Safety guarantees:
- Refuses any `--out-dir` inside the repository tree.
- Verifies all frozen verifier/grader/policy hashes against the freeze manifest.
- Verifies 300 rows (240 distinct root problems + 60 linked perturbations, 38 families),
  0 template-family overlap with Cal-72 and Cal-36, 0 5-level contamination hits against
  all non-sealed corpora + Cal-72 + Cal-36, and 300/300 strict blindness on
  `final300_inference_blind.jsonl`.
- NEVER prints any gold answers, prompts, reference solutions, or seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import edgethink_eval_suite as eval_suite  # noqa: E402
import verified_solver as vs  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def verify_owner_final300_bundle(
    *,
    out_dir: Path,
    freeze_manifest_path: Path = REPO_ROOT / "configs" / "edgethink" / "plan_b_final300_freeze_manifest.json",
    cal72_path: Path = REPO_ROOT / "artifacts" / "edgethink_eval" / "cal72_dev.jsonl",
    cal36_path: Path = REPO_ROOT / "artifacts" / "edgethink_eval" / "cal36_b1r_fresh_dev.jsonl",
) -> dict[str, Any]:
    """Audit owner-generated Final-300 directory outside git without printing gold or prompts."""
    resolved = eval_suite.validate_outside_repo(out_dir)
    gold_path = resolved / "final300_owner_gold.jsonl"
    blind_path = resolved / "final300_inference_blind.jsonl"
    if not gold_path.is_file() or not blind_path.is_file():
        raise FileNotFoundError(
            f"Expected final300_owner_gold.jsonl and final300_inference_blind.jsonl inside {resolved}"
        )

    # 1. Verify frozen verifier/grader/policy manifest integrity
    manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
    frozen_files = manifest["frozen_verifier_and_graders_verbatim"]["files"]
    for key, finfo in frozen_files.items():
        actual = _sha256_file(REPO_ROOT / finfo["path"])
        if actual != finfo["sha256"]:
            raise RuntimeError(f"Frozen file drift detected on {key} ({finfo['path']}): {actual} != {finfo['sha256']}")
    runner_sha = hashlib.sha256(vs._BASETEN_FIXED_RUNNER.encode("utf-8")).hexdigest()
    expected_runner_sha = manifest["frozen_verifier_and_graders_verbatim"]["baseten_fixed_runner_sha256"]
    if runner_sha != expected_runner_sha:
        raise RuntimeError(f"_BASETEN_FIXED_RUNNER drift: {runner_sha} != {expected_runner_sha}")

    # 2. Load owner gold + blind JSONLs in memory strictly for verification (zero prompt/gold printing)
    gold_rows = _load_jsonl(gold_path)
    blind_rows = _load_jsonl(blind_path)
    if len(gold_rows) != 300 or len(blind_rows) != 300:
        raise RuntimeError(f"Expected 300/300 Final-300 rows, got gold={len(gold_rows)} blind={len(blind_rows)}")

    gold_ids = [str(r["id"]) for r in gold_rows]
    blind_ids = [str(r["id"]) for r in blind_rows]
    if gold_ids != blind_ids or len(set(gold_ids)) != 300:
        raise RuntimeError("Final-300 gold/blind ID alignment or uniqueness check failed")

    # 3. Verify 300/300 strict blindness on final300_inference_blind.jsonl
    for brow in blind_rows:
        eval_suite.assert_inference_item_blind(brow)

    # 4. Verify structure (240 distinct roots + 60 linked perturbations, 38 families)
    struct = eval_suite.summarize_suite_structure(gold_rows)
    if (
        struct["total_items"] != 300
        or struct["primary_independent_roots"] != 240
        or struct["linked_robustness_variants"] != 60
        or struct["distinct_family_count"] != 38
    ):
        raise RuntimeError(f"Unexpected Final-300 structure: {struct}")

    # 5. Verify 0 template-family overlap with Cal-72 and Cal-36
    final_fams = {str(r["family"]) for r in gold_rows}
    cal_fams = set(eval_suite.ALL_CAL_FAMILIES)
    extra_corpora: dict[str, list[str]] = {}
    if cal72_path.is_file():
        c72 = _load_jsonl(cal72_path)
        cal_fams.update(str(r["family"]) for r in c72)
        extra_corpora["cal72_dev"] = [str(r["prompt"]) for r in c72]
    if cal36_path.is_file():
        c36 = _load_jsonl(cal36_path)
        cal_fams.update(str(r["family"]) for r in c36)
        extra_corpora["cal36_b1r_fresh"] = [str(r["prompt"]) for r in c36]

    shared_fams = sorted(final_fams & cal_fams)
    if shared_fams:
        raise RuntimeError(f"Final-300 shares template families with Cal-72/Cal-36: {shared_fams}")

    # 6. Verify 0 5-level contamination hits against non-sealed corpora + Cal-72 + Cal-36
    non_sealed = eval_suite.load_local_non_sealed_corpora(REPO_ROOT)
    contam = eval_suite.run_five_level_non_sealed_contamination_check(
        gold_rows,
        {**non_sealed, **extra_corpora},
    )
    if not contam["passed"]:
        raise RuntimeError(f"Final-300 failed 5-level contamination check: {contam['hit_counts']}")

    return {
        "schema": "edgethink.final300_owner_bundle_verification.v1",
        "status": "VERIFIED_READY_FOR_BLIND_B2_B3",
        "outside_repo_verified": True,
        "frozen_manifest_and_graders_verified": True,
        "blind_file_path": str(blind_path),
        "blind_sha256": _sha256_file(blind_path),
        "gold_file_isolated_outside_git": True,
        "gold_sha256_owner_only": _sha256_file(gold_path),
        "n_total": 300,
        "n_distinct_root_problems": 240,
        "n_linked_perturbations": 60,
        "distinct_families": 38,
        "roots_by_domain": struct["roots_by_domain"],
        "variants_by_domain": struct["variants_by_domain"],
        "template_family_overlap_with_cal72_and_cal36": 0,
        "five_level_contamination_passed": True,
        "five_level_contamination_hit_counts": contam["hit_counts"],
        "corpora_checked_counts": contam["corpora_checked"],
        "strict_inference_blindness_count": "300/300",
        "gold_or_prompts_printed": False,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Owner-only zero-disclosure Final-300 bundle verifier.")
    p.add_argument("--out-dir", type=Path, required=True, help="Outside-repo Final-300 directory.")
    p.add_argument(
        "--freeze-manifest",
        type=Path,
        default=REPO_ROOT / "configs" / "edgethink" / "plan_b_final300_freeze_manifest.json",
    )
    args = p.parse_args(argv)
    report = verify_owner_final300_bundle(out_dir=args.out_dir, freeze_manifest_path=args.freeze_manifest)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
