"""Three-seed confirmation of the pre-Wave-D H3-Affine-4 and Google's W4 QAT release against H3-QAT-4.

    python scripts/edgethink/wave_g_baselines.py --out logs/23f/three_seed_baselines.json

Each arm is the frozen 710 prompts on request seeds 0, 1 and 2, scored by the frozen grader; contrasts are the
problem-level paired bootstrap over seed-averaged items (``wave_e_verify.contrast_rows``), Holm across the
contrasts' four primary suites. The seeds are inference seeds of fixed checkpoints: the intervals cover prompts and
sampling, not training replication.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import score_bench_22f as scoring  # noqa: E402
import smpo_21d_data as seeds_21d  # noqa: E402
import wave_e_verify as wave_e  # noqa: E402

ARMS = {
    "h3qat_int4": "h3_qat_ple_int4",
    "h3affine_int4": "conv_w4_h3_affine_ple_int4",
    "google_qat": "google_qat_w4a16",
    "stock_bf16": "stock_bf16",
}
CONTRASTS = (("h3qat_int4", "h3affine_int4"), ("h3qat_int4", "google_qat"), ("google_qat", "stock_bf16"))


def seed_dirs(target: str) -> list[Path]:
    dirs = [wave_e.DEPLOY_DIR / f"{target}_seed{seed}" for seed in wave_e.SEEDS]
    missing = [str(d) for d in dirs if not d.is_dir()]
    if missing:
        raise SystemExit(f"missing scored seed directories: {missing}")
    return dirs


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    records = {name: scoring.score_seed_dirs(seed_dirs(target), name) for name, target in ARMS.items()}
    contrasts = {f"{a}_minus_{b}": wave_e.contrast_rows(records[a], records[b]) for a, b in CONTRASTS}
    family = wave_e.apply_holm(contrasts)
    body = {
        "note": __doc__.split("\n\n")[-1].strip(),
        "arms": {name: seeds_21d.aggregate_seeds_21d(list(recs)) for name, recs in records.items()},
        "contrasts": contrasts, "holm_family": family,
    }  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(body, indent=2, default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
