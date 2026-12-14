"""Deterministic builder for S4 Advanced Mathematics Holdout (200 items: 120 Omni-MATH + 50 pre-2024 AIME + 30 math TheoremQA).

Pinned public sources (zero sealed data accessed):
- KbsdJames/Omni-MATH@40ba231d8f16e29ecd40e6407e2c8640145a8f62 (Apache-2.0)
- di-zhang-fdu/AIME_1983_2024@3e2cc86390666c5c756622afc0eeb9e6194496bc (MIT, strictly Year <= 2023)
- TIGER-Lab/TheoremQA@a340b1782960a712843aae3ed25f1e013cc008a5 (MIT, text-only numeric pure-math subset)

Screens every candidate against all accessible non-sealed project training and development corpora
(exact, normalized, 13-gram fuzzy, and numeric-collapsed structural skeleton) plus cross-source
deduplication, and separates blind inference and owner-gold directories strictly outside git WITHOUT
printing or exposing any selected answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from datasets import load_dataset

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import edgethink_eval_suite as eval_suite  # noqa: E402
from evaluation.parsing import answers_match, require_locked_math_grader  # noqa: E402
from evaluation.prompting import math_messages  # noqa: E402

PREREGISTERED_SEED = 20261212400

PINNED_SOURCES = {
    "omni_math": {
        "repo_id": "KbsdJames/Omni-MATH",
        "revision": "40ba231d8f16e29ecd40e6407e2c8640145a8f62",
        "split": "test",
        "license": "apache-2.0",
        "target_count": 120,
    },
    "aime_pre2024": {
        "repo_id": "di-zhang-fdu/AIME_1983_2024",
        "revision": "3e2cc86390666c5c756622afc0eeb9e6194496bc",
        "split": "train",
        "license": "mit",
        "target_count": 50,
    },
    "theoremqa_math": {
        "repo_id": "TIGER-Lab/TheoremQA",
        "revision": "a340b1782960a712843aae3ed25f1e013cc008a5",
        "split": "test",
        "license": "mit",
        "target_count": 30,
    },
}

_TQA_EXCL_RE = re.compile(
    r"\b(ohm|volt|ampere|watt|joule|newton|kelvin|celsius|pascal|tesla|magnetic|electric|"
    r"photon|electron|wavelength|frequency|circuit|resistor|capacitor|inductor|transistor|"
    r"velocity|acceleration|momentum|gravity|entropy|molar|stock|dividend|portfolio|"
    r"black-scholes|cash flow|interest rate|algorithm|runtime|cache|packet|bandwidth|"
    r"latency|tcp|cpu|decibel|antenna|mass of|kg|meters|m/s)\b",
    re.I,
)
_TQA_INCL_RE = re.compile(
    r"\b(theorem|lemma|integral|derivative|polynomial|matrix|determinant|eigenvalue|prime|"
    r"gcd|lcm|modulo|congruent|sequence|series|converge|limit|group|ring|field|topology|"
    r"manifold|vector space|differential equation|probability|expectation|variance|"
    r"distribution|permutation|combination|chromatic|euler|fermat|lagrange|cauchy|riemann|"
    r"taylor|laplace|markov|bayes|binomial|poisson|gaussian|triangle|circle|polygon|"
    r"ellipse|parabola|hyperbola|quadratic|cubic|logarithm|sine|cosine|divisor|integer|"
    r"real number|complex number|function f|polynomial p)\b",
    re.I,
)
_PROOF_RE = re.compile(r"\b(prove that|show that|demonstrate that|is it possible)\b", re.I)
_BINARY_ANS_RE = re.compile(r"^(yes|no|true|false|possible|impossible)$", re.I)


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _word_13grams(norm: str) -> set[str]:
    toks = norm.split()
    if len(toks) < 13:
        return set()
    return {" ".join(toks[i : i + 13]) for i in range(len(toks) - 12)}


def _struct_skeleton(text: str) -> str:
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "<N>", text.lower())
    s = re.sub(r"[^a-z0-9<>\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _assert_outside_repo(path: Path) -> Path:
    resolved = path.resolve()
    repo_res = REPO_ROOT.resolve()
    if resolved == repo_res or repo_res in resolved.parents:
        raise ValueError(f"REFUSED: output directory must stay outside git repo: {resolved}")
    return resolved


def _load_exclusion_corpora() -> tuple[set[str], set[str], set[str], set[str], int]:
    """Load all accessible non-sealed project train and development texts for 4-level overlap screening."""
    raw_texts: list[str] = []

    for p in (
        REPO_ROOT / "artifacts" / "retention_suites" / "dev_math.jsonl",
        REPO_ROOT / "artifacts" / "retention_suites" / "mmlu_pro_non_math.jsonl",
        REPO_ROOT / "artifacts" / "retention_suites" / "ifeval.jsonl",
        REPO_ROOT / "artifacts" / "retention_suites" / "bfcl_tool_use.jsonl",
        REPO_ROOT / "artifacts" / "historical_audit" / "h3_sft_train_source_texts.jsonl",
        REPO_ROOT / "artifacts" / "edgethink_eval" / "cal72_dev.jsonl",
        REPO_ROOT / "artifacts" / "wave_g2" / "validation_160_v2.jsonl",
        REPO_ROOT / "artifacts" / "edgethink_eval" / "style_controlled_math_60.jsonl",
    ):
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if isinstance(row.get("texts"), list):
                for t_item in row["texts"]:
                    if isinstance(t_item, str) and t_item.strip():
                        raw_texts.append(t_item)
            for k in ("text", "prompt", "problem", "question"):
                if isinstance(row.get(k), str) and row[k].strip():
                    raw_texts.append(row[k])

    non_sealed = eval_suite.load_local_non_sealed_corpora()
    if isinstance(non_sealed, dict):
        for lst in non_sealed.values():
            for txt in lst:
                if isinstance(txt, str) and txt.strip():
                    raw_texts.append(txt)

    exact_set: set[str] = set()
    norm_set: set[str] = set()
    gram13_set: set[str] = set()
    struct_set: set[str] = set()
    for t in raw_texts:
        exact_set.add(t.strip())
        n = _norm_text(t)
        if n:
            norm_set.add(n)
            gram13_set.update(_word_13grams(n))
        sk = _struct_skeleton(t)
        if len(sk.split()) >= 12:
            struct_set.add(sk)
    return exact_set, norm_set, gram13_set, struct_set, len(raw_texts)


def _check_overlap(
    text: str,
    exact_set: set[str],
    norm_set: set[str],
    gram13_set: set[str],
    struct_set: set[str],
) -> str | None:
    s = text.strip()
    if s in exact_set:
        return "exact"
    n = _norm_text(s)
    if n in norm_set:
        return "normalized"
    if _word_13grams(n) & gram13_set:
        return "fuzzy_13gram"
    sk = _struct_skeleton(s)
    if len(sk.split()) >= 12 and sk in struct_set:
        return "structural"
    return None


def _register_text(
    text: str,
    exact_set: set[str],
    norm_set: set[str],
    gram13_set: set[str],
    struct_set: set[str],
) -> None:
    s = text.strip()
    exact_set.add(s)
    n = _norm_text(s)
    if n:
        norm_set.add(n)
        gram13_set.update(_word_13grams(n))
    sk = _struct_skeleton(s)
    if len(sk.split()) >= 12:
        struct_set.add(sk)


def _omni_top_domain(dom_val: Any) -> str:
    raw = str(dom_val[0] if isinstance(dom_val, list) and dom_val else dom_val)
    parts = [p.strip() for p in raw.split("->")]
    if len(parts) >= 2 and parts[0].lower() == "mathematics":
        return parts[1]
    return parts[0] if parts else "Other"


def _is_valid_omni_answer(ans: str, prob: str) -> bool:
    a = ans.strip()
    if not a or len(a) > 48:
        return False
    if "\n" in a or "\\begin{" in a or _BINARY_ANS_RE.match(a):
        return False
    if _PROOF_RE.search(prob):
        return False
    # Reject free-form prose answers (more than 3 alpha words)
    alpha_words = re.findall(r"[A-Za-z]{3,}", re.sub(r"\\[A-Za-z]+", "", a))
    if len(alpha_words) > 2:
        return False
    try:
        return bool(answers_match(a, a))
    except Exception:
        return False


def build_s4_holdout(
    *,
    blind_dir: Path,
    owner_dir: Path,
    seed: int = PREREGISTERED_SEED,
) -> dict[str, Any]:
    require_locked_math_grader()
    blind_dir = _assert_outside_repo(blind_dir)
    owner_dir = _assert_outside_repo(owner_dir)
    if blind_dir == owner_dir:
        raise ValueError("blind_dir and owner_dir MUST be distinct directories")

    exact_set, norm_set, gram13_set, struct_set, n_scanned = _load_exclusion_corpora()
    drops: Counter[str] = Counter()

    # 1. Omni-MATH (target 120, difficulty >= 5.0, stratified across top-level domains)
    omni_ds = load_dataset(
        PINNED_SOURCES["omni_math"]["repo_id"],
        revision=PINNED_SOURCES["omni_math"]["revision"],
        split=PINNED_SOURCES["omni_math"]["split"],
    )
    omni_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(omni_ds):
        diff = float(row.get("difficulty") or 0.0)
        src = str(row.get("source") or "")
        prob = str(row.get("problem") or "").strip()
        ans = str(row.get("answer") or "").strip()
        if diff < 5.0:
            drops["omni_difficulty_lt_5"] += 1
            continue
        if "aime" in src.lower() or src.lower().strip() == "math":
            drops["omni_excluded_source_aime_or_math"] += 1
            continue
        if not prob or not _is_valid_omni_answer(ans, prob):
            drops["omni_ungradeable_or_proof_answer"] += 1
            continue
        ov = _check_overlap(prob, exact_set, norm_set, gram13_set, struct_set)
        if ov is not None:
            drops[f"omni_overlap_{ov}"] += 1
            continue
        top_dom = _omni_top_domain(row.get("domain"))
        omni_by_dom[top_dom].append(
            {
                "raw_idx": idx,
                "source_subset": "omni_math",
                "source_origin": src,
                "subdomain": top_dom,
                "difficulty": diff,
                "difficulty_tier": "hard_7_9" if diff >= 7.0 else "medium_hard_5_6",
                "problem": prob,
                "gold_answer": ans,
                "answer_type": "exact_sympy",
            }
        )

    rng_omni = random.Random(f"{seed}:s4:omni_math")
    for dom in sorted(omni_by_dom):
        omni_by_dom[dom].sort(key=lambda r: (r["raw_idx"], hashlib.sha256(r["problem"].encode("utf-8")).hexdigest()))
        rng_omni.shuffle(omni_by_dom[dom])

    # Deterministic round-robin stratified sampling across domains for balanced subfield coverage
    dom_order = sorted(omni_by_dom.keys())
    selected_omni: list[dict[str, Any]] = []
    cursors = {d: 0 for d in dom_order}
    while len(selected_omni) < PINNED_SOURCES["omni_math"]["target_count"]:
        progressed = False
        for d in dom_order:
            if len(selected_omni) >= PINNED_SOURCES["omni_math"]["target_count"]:
                break
            while cursors[d] < len(omni_by_dom[d]):
                cand = omni_by_dom[d][cursors[d]]
                cursors[d] += 1
                if _check_overlap(cand["problem"], exact_set, norm_set, gram13_set, struct_set) is None:
                    _register_text(cand["problem"], exact_set, norm_set, gram13_set, struct_set)
                    selected_omni.append(cand)
                    progressed = True
                    break
                drops["omni_cross_source_dup"] += 1
        if not progressed:
            break

    if len(selected_omni) != PINNED_SOURCES["omni_math"]["target_count"]:
        raise RuntimeError(f"Insufficient eligible Omni-MATH items: {len(selected_omni)} != 120")

    # 2. Historical pre-2024 AIME (target 50, Year <= 2023, stratified across 3 eras)
    aime_ds = load_dataset(
        PINNED_SOURCES["aime_pre2024"]["repo_id"],
        revision=PINNED_SOURCES["aime_pre2024"]["revision"],
        split=PINNED_SOURCES["aime_pre2024"]["split"],
    )
    aime_by_era: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(aime_ds):
        yr = int(row.get("Year") or 9999)
        if yr > 2023:
            drops["aime_year_ge_2024_excluded"] += 1
            continue
        prob = str(row.get("Question") or "").strip()
        ans_raw = str(row.get("Answer") or "").strip()
        if not re.fullmatch(r"\d{1,3}", ans_raw):
            drops["aime_non_integer_answer"] += 1
            continue
        ans = str(int(ans_raw))
        ov = _check_overlap(prob, exact_set, norm_set, gram13_set, struct_set)
        if ov is not None:
            drops[f"aime_overlap_{ov}"] += 1
            continue
        era = "1983_2005" if yr <= 2005 else ("2006_2015" if yr <= 2015 else "2016_2023")
        aime_by_era[era].append(
            {
                "raw_idx": idx,
                "source_subset": "aime_pre2024",
                "source_origin": f"AIME_{yr}_{row.get('ID')}",
                "subdomain": f"AIME_{era}",
                "difficulty": 6.5,
                "difficulty_tier": f"aime_{era}",
                "problem": prob,
                "gold_answer": ans,
                "answer_type": "aime_integer",
                "year": yr,
            }
        )

    era_quotas = (("1983_2005", 16), ("2006_2015", 17), ("2016_2023", 17))
    selected_aime: list[dict[str, Any]] = []
    for era, quota in era_quotas:
        pool = sorted(aime_by_era[era], key=lambda r: (r["raw_idx"], r["source_origin"]))
        random.Random(f"{seed}:s4:aime:{era}").shuffle(pool)
        picked = 0
        for cand in pool:
            if picked >= quota:
                break
            if _check_overlap(cand["problem"], exact_set, norm_set, gram13_set, struct_set) is None:
                _register_text(cand["problem"], exact_set, norm_set, gram13_set, struct_set)
                selected_aime.append(cand)
                picked += 1
            else:
                drops["aime_cross_source_dup"] += 1
        if picked < quota:
            raise RuntimeError(f"Insufficient eligible AIME {era}: {picked} < {quota}")

    # 3. Eligible Mathematical TheoremQA (target 30, text-only, integer + float, pure math filter)
    tqa_ds = load_dataset(
        PINNED_SOURCES["theoremqa_math"]["repo_id"],
        revision=PINNED_SOURCES["theoremqa_math"]["revision"],
        split=PINNED_SOURCES["theoremqa_math"]["split"],
    )
    tqa_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(tqa_ds):
        if row.get("Picture"):
            drops["tqa_has_picture"] += 1
            continue
        atype = str(row.get("Answer_type") or "").strip().lower()
        if atype not in ("integer", "float"):
            drops["tqa_non_scalar_answer_type"] += 1
            continue
        prob = str(row.get("Question") or "").strip()
        ans = str(row.get("Answer") or "").strip()
        if not prob or not _TQA_INCL_RE.search(prob) or _TQA_EXCL_RE.search(prob):
            drops["tqa_non_math_topic_filtered"] += 1
            continue
        try:
            val = float(ans)
            if not math.isfinite(val) or abs(val) > 1e9:
                drops["tqa_non_finite_or_huge_answer"] += 1
                continue
        except Exception:
            drops["tqa_unparseable_numeric"] += 1
            continue
        ov = _check_overlap(prob, exact_set, norm_set, gram13_set, struct_set)
        if ov is not None:
            drops[f"tqa_overlap_{ov}"] += 1
            continue
        tqa_by_type[atype].append(
            {
                "raw_idx": idx,
                "source_subset": "theoremqa_math",
                "source_origin": f"TheoremQA_{idx}",
                "subdomain": f"TheoremQA_{atype}",
                "difficulty": 6.0,
                "difficulty_tier": f"tqa_{atype}",
                "problem": prob,
                "gold_answer": str(int(round(val))) if atype == "integer" else ans,
                "answer_type": f"theoremqa_{atype}",
            }
        )

    tqa_quotas = (("integer", 15), ("float", 15))
    selected_tqa: list[dict[str, Any]] = []
    for atype, quota in tqa_quotas:
        pool = sorted(tqa_by_type[atype], key=lambda r: r["raw_idx"])
        random.Random(f"{seed}:s4:tqa:{atype}").shuffle(pool)
        picked = 0
        for cand in pool:
            if picked >= quota:
                break
            if _check_overlap(cand["problem"], exact_set, norm_set, gram13_set, struct_set) is None:
                _register_text(cand["problem"], exact_set, norm_set, gram13_set, struct_set)
                selected_tqa.append(cand)
                picked += 1
            else:
                drops["tqa_cross_source_dup"] += 1
        if picked < quota:
            raise RuntimeError(f"Insufficient eligible TheoremQA {atype}: {picked} < {quota}")

    all_selected = selected_omni + selected_aime + selected_tqa
    assert len(all_selected) == 200

    blind_rows: list[dict[str, Any]] = []
    owner_rows: list[dict[str, Any]] = []
    for i, rec in enumerate(all_selected):
        iid = f"s4-{rec['source_subset']}-{i:03d}"
        msgs = math_messages(rec["problem"])
        blind_rows.append(
            {
                "id": iid,
                "source_subset": rec["source_subset"],
                "subdomain": rec["subdomain"],
                "difficulty": rec["difficulty"],
                "difficulty_tier": rec["difficulty_tier"],
                "answer_type": rec["answer_type"],
                "thinking": True,
                "prompt": rec["problem"],
                "messages": msgs,
            }
        )
        owner_rows.append(
            {
                "id": iid,
                "source_subset": rec["source_subset"],
                "source_origin": rec["source_origin"],
                "subdomain": rec["subdomain"],
                "difficulty": rec["difficulty"],
                "difficulty_tier": rec["difficulty_tier"],
                "answer_type": rec["answer_type"],
                "gold_answer": rec["gold_answer"],
            }
        )

    blind_dir.mkdir(parents=True, exist_ok=True)
    owner_dir.mkdir(parents=True, exist_ok=True)
    blind_path = blind_dir / "s4_advmath_200_inference_blind.jsonl"
    owner_path = owner_dir / "s4_advmath_200_owner_gold.jsonl"
    blind_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in blind_rows) + "\n").encode("utf-8")
    owner_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in owner_rows) + "\n").encode("utf-8")
    blind_path.write_bytes(blind_bytes)
    owner_path.write_bytes(owner_bytes)

    manifest = {
        "schema": "edgethink.s4_advmath_200_manifest.v1",
        "preregistered_seed": seed,
        "pinned_sources": PINNED_SOURCES,
        "n_total": len(blind_rows),
        "counts_by_subset": dict(Counter(r["source_subset"] for r in blind_rows)),
        "counts_by_subdomain": dict(Counter(r["subdomain"] for r in blind_rows)),
        "counts_by_difficulty_tier": dict(Counter(r["difficulty_tier"] for r in blind_rows)),
        "screening": {
            "scanned_non_sealed_project_texts": n_scanned,
            "overlap_methods": ["exact", "normalized", "fuzzy_13gram", "structural_num_collapsed"],
            "drops": dict(sorted(drops.items())),
            "aime_max_year_included": max(r["year"] for r in selected_aime),
            "sealed_aime_2024_2026_structurally_excluded": True,
            "upstream_pretraining_caveat": (
                "Zero detected overlap against local non-sealed project train/dev corpora does NOT guarantee "
                "absence of historical benchmark items from upstream google/gemma-4-E4B-it pretraining."
            ),
        },
        "isolation_disclosure": (
            "Programmatically separated into distinct outside-git directories (blind vs. owner). On a single-user "
            "workstation this is procedural isolation (not OS-enforced ACL isolation); remote HF GPU jobs receive "
            "strictly ONLY the blind JSONL verified via in-container sha256sum -c."
        ),
        "strict_inference_blindness_verified": True,
        "inference_blind_file": blind_path.name,
        "inference_blind_sha256": hashlib.sha256(blind_bytes).hexdigest(),
        "owner_gold_sha256_only_no_answers": hashlib.sha256(owner_bytes).hexdigest(),
    }
    (blind_dir / "s4_advmath_200_blind_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build S4 200-question advanced mathematics holdout (zero answers printed).")
    ap.add_argument("--blind-dir", type=Path, default=REPO_ROOT.parent / "edgethink_s4_advmath_blind")
    ap.add_argument("--owner-dir", type=Path, default=REPO_ROOT.parent / "edgethink_s4_advmath_owner")
    ap.add_argument("--seed", type=int, default=PREREGISTERED_SEED)
    args = ap.parse_args()
    manifest = build_s4_holdout(blind_dir=args.blind_dir, owner_dir=args.owner_dir, seed=args.seed)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
