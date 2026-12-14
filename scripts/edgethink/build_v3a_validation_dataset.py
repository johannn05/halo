"""Deterministic builder for the 120-item fresh V3-A validation population (strictly outside Git).

Constructs 120 brand-new, unseen problem instances from a fixed preregistered seed:
- 40 strong acid/base mixture problems (acidic, basic, equivalence-point, alternate phrasings,
  and 4 explicit out-of-scope applicability guards: 2 pOH + 2 diprotic H2SO4).
- 40 arithmetic/geometric/arithmetico-geometric series problems (standard & alternate phrasings,
  pure arithmetic, pure geometric, r=1 boundary, and 4 applicability guards: 2 float64-overflow
  large-n + 2 modular-remainder sums).
- 40 unaffected mathematics/STEM control problems (20 math across 5 families + 20 STEM across 5 families).

Separation & isolation:
- Writes ``v3a_inference_blind.jsonl`` (strictly blind, zero gold/answer/params) and
  ``v3a_owner_gold.jsonl`` to an output directory STRICTLY outside the Git repository.
- Computes SHA-256 digests and aggregate composition statistics WITHOUT printing any gold answers
  or individual problem prompts.
- Screens all 120 prompts against public development corpora (Cal-72, Eval-80, S4 blind, S5a blind)
  for exact and normalized duplicates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import edgethink_eval_suite as eval_suite  # noqa: E402

GENERATOR_VERSION = "v3a_fresh_val.v1"
DEFAULT_SEED = 20261211300
DEFAULT_OUT_DIR = REPO_ROOT.parent / "edgethink_v3a_validation"

_WS_RE = re.compile(r"\s+")


def _norm_text(s: str) -> str:
    return _WS_RE.sub(" ", s.strip().lower())


def _is_inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(REPO_ROOT.resolve())
        return True
    except ValueError:
        return False


def _exact_ph_charge_balance(c_net_acid: float) -> float:
    """Exact monoprotic strong-acid/strong-base pH at 25 degC (Kw = 1e-14)."""
    kw = 1e-14
    if c_net_acid >= 0.0:
        h = 0.5 * (c_net_acid + math.sqrt(c_net_acid * c_net_acid + 4.0 * kw))
        return -math.log10(h)
    oh = 0.5 * (-c_net_acid + math.sqrt(c_net_acid * c_net_acid + 4.0 * kw))
    return 14.0 + math.log10(oh)


def _make_stem_record(
    *,
    item_id: str,
    family: str,
    family_group: str,
    sub_bucket: str,
    prompt: str,
    solver_val: float,
    verifier_val: float,
    unit: str | None,
    round_dp: int,
    seed: int,
    params: Mapping[str, Any],
    expected_v3_applicable: bool,
) -> dict[str, Any]:
    if abs(solver_val - verifier_val) > 1e-6 * max(abs(verifier_val), 1.0):
        raise ValueError(f"Independent solver/verifier mismatch on {item_id}: {solver_val} != {verifier_val}")
    gold_num_str = f"{round(solver_val, round_dp):.{round_dp}f}"
    gold_with_unit = f"{gold_num_str} {unit}" if unit else gold_num_str
    return {
        "id": item_id,
        "split": "v3a_fresh_val",
        "domain": "stem",
        "answer_type": "numeric",
        "family": family,
        "family_group": family_group,
        "sub_bucket": sub_bucket,
        "expected_v3_applicable": expected_v3_applicable,
        "root_id": item_id,
        "is_robustness_variant": False,
        "thinking": True,
        "prompt": prompt,
        "messages": eval_suite.math_messages(prompt),
        "tools": None,
        "answer": gold_num_str,
        "gold": gold_with_unit,
        "gold_unit": unit,
        "tolerance": 0.01,
        "generator_seed": seed,
        "generator_parameters": dict(params),
        "verification_proof_meta": {"verified": True, "solver_answer": solver_val, "verifier_answer": verifier_val},
    }


def _make_math_record(
    *,
    item_id: str,
    family: str,
    family_group: str,
    sub_bucket: str,
    prompt: str,
    solver_val: Fraction,
    verifier_val: Fraction,
    seed: int,
    params: Mapping[str, Any],
    expected_v3_applicable: bool,
) -> dict[str, Any]:
    if solver_val != verifier_val:
        raise ValueError(f"Independent math solver/verifier mismatch on {item_id}: {solver_val} != {verifier_val}")
    gold_str = str(solver_val.numerator) if solver_val.denominator == 1 else f"\\frac{{{solver_val.numerator}}}{{{solver_val.denominator}}}"
    return {
        "id": item_id,
        "split": "v3a_fresh_val",
        "domain": "math",
        "answer_type": "math",
        "family": family,
        "family_group": family_group,
        "sub_bucket": sub_bucket,
        "expected_v3_applicable": expected_v3_applicable,
        "root_id": item_id,
        "is_robustness_variant": False,
        "thinking": True,
        "prompt": prompt,
        "messages": eval_suite.math_messages(prompt),
        "tools": None,
        "answer": gold_str,
        "gold": gold_str,
        "gold_unit": None,
        "tolerance": None,
        "generator_seed": seed,
        "generator_parameters": dict(params),
        "verification_proof_meta": {"verified": True, "solver_answer": str(solver_val), "verifier_answer": str(verifier_val)},
    }


def _make_blind_item(gold_item: Mapping[str, Any]) -> dict[str, Any]:
    blind = eval_suite.make_blind_inference_item(gold_item)
    blind["family_group"] = str(gold_item["family_group"])
    blind["sub_bucket"] = str(gold_item["sub_bucket"])
    blind["expected_v3_applicable"] = bool(gold_item["expected_v3_applicable"])
    eval_suite.assert_inference_item_blind(blind)
    return blind


def _generate_ph_40(seed: int, seen: set[str]) -> list[dict[str, Any]]:
    """Generate 40 fresh strong acid/base mixture problems with targeted defect, boundary, and OOS coverage."""
    rng = random.Random(seed + 101)
    items: list[dict[str, Any]] = []

    def _add_unique(rec: dict[str, Any]) -> bool:
        norm = _norm_text(rec["prompt"])
        if norm in seen:
            return False
        seen.add(norm)
        items.append(rec)
        return True

    # A. 24 standard acidic (18) + basic (6) HCl + NaOH mixtures (same structure as Final-300 defect family)
    acid_count = 0
    base_count = 0
    idx = 0
    while acid_count < 18 or base_count < 6:
        va = rng.randint(25, 180)
        vb = rng.randint(25, 180)
        if acid_count < 18:
            ma = round(rng.uniform(0.18, 0.55), 2)
            mb = round(rng.uniform(0.05, 0.22), 2)
            want_acid = True
        else:
            ma = round(rng.uniform(0.05, 0.20), 2)
            mb = round(rng.uniform(0.22, 0.55), 2)
            want_acid = False
        c_net = (va * ma - vb * mb) / (va + vb)
        if want_acid and not (0.015 <= c_net <= 0.45):
            continue
        if (not want_acid) and not (-0.45 <= c_net <= -0.015):
            continue
        ph1 = _exact_ph_charge_balance(c_net)
        ph2 = (-math.log10(c_net)) if c_net > 0 else (14.0 + math.log10(-c_net))
        reword = (idx % 2 == 1)
        if reword:
            prompt = (
                f"Mix {va} mL of {ma} M HCl with {vb} mL of {mb} M NaOH at 25 degC "
                f"(assume additive volumes and K_w = 1e-14). Find the resulting solution pH, rounded to 2 decimal places."
            )
        else:
            prompt = (
                f"Calculate the pH at 25 degC after combining {va} mL of {ma} M strong acid HCl with "
                f"{vb} mL of {mb} M strong base NaOH (assume additive volumes). Round to 2 decimal places."
            )
        rec = _make_stem_record(
            item_id=f"v3a-ph-std-{idx:03d}",
            family="fin_ph_strong_acid_base_mix",
            family_group="ph_strong_acid_base_mix",
            sub_bucket="standard_acidic" if want_acid else "standard_basic",
            prompt=prompt,
            solver_val=ph1,
            verifier_val=ph2,
            unit=None,
            round_dp=2,
            seed=seed,
            params={"va_ml": va, "ma": ma, "vb_ml": vb, "mb": mb},
            expected_v3_applicable=True,
        )
        if _add_unique(rec):
            idx += 1
            if want_acid:
                acid_count += 1
            else:
                base_count += 1

    # B. 6 tight low-pH acidic stress cases (pH ~ 0.40 - 1.15, where V2 abs_tol=0.03 is 3x-6x too loose)
    low_count = 0
    while low_count < 6:
        va = rng.randint(60, 200)
        vb = rng.randint(20, 90)
        ma = round(rng.uniform(0.35, 0.75), 2)
        mb = round(rng.uniform(0.05, 0.25), 2)
        c_net = (va * ma - vb * mb) / (va + vb)
        if not (0.08 <= c_net <= 0.42):
            continue
        ph1 = _exact_ph_charge_balance(c_net)
        ph2 = -math.log10(c_net)
        prompt = (
            f"Calculate the pH at 25 degC after combining {va} mL of {ma} M strong acid HCl with "
            f"{vb} mL of {mb} M strong base NaOH (assume additive volumes). Round to 2 decimal places."
        )
        rec = _make_stem_record(
            item_id=f"v3a-ph-low-{low_count:03d}",
            family="fin_ph_strong_acid_base_mix",
            family_group="ph_strong_acid_base_mix",
            sub_bucket="low_ph_stress",
            prompt=prompt,
            solver_val=ph1,
            verifier_val=ph2,
            unit=None,
            round_dp=2,
            seed=seed,
            params={"va_ml": va, "ma": ma, "vb_ml": vb, "mb": mb},
            expected_v3_applicable=True,
        )
        if _add_unique(rec):
            low_count += 1

    # C. 6 alternate-phrasing & boundary monoprotic strong acid/base cases (all V3-applicable)
    alt_specs = [
        # 2 exact equivalence point cases (pH = 7.00; V2 crashes with log10(0)!)
        ("equiv_1", 60, 0.25, 100, 0.15, "Mix 60 mL of 0.25 M HCl with 100 mL of 0.15 M NaOH at 25 degC (assume additive volumes and K_w = 1e-14). Find the resulting solution pH, rounded to 2 decimal places."),
        ("equiv_2", 75, 0.20, 50, 0.30, "Calculate the pH at 25 degC after combining 75 mL of 0.20 M strong acid HCl with 50 mL of 0.30 M strong base NaOH (assume additive volumes). Round to 2 decimal places."),
        # 2 reversed base-first phrasing (NaOH first, HCl second)
        ("rev_1", 90, 0.35, 60, 0.15, "Mix 60 mL of 0.15 M NaOH with 90 mL of 0.35 M HCl at 25 degC (assume additive volumes and K_w = 1e-14). Find the resulting solution pH, rounded to 2 decimal places."),
        ("rev_2", 45, 0.12, 105, 0.28, "Calculate the pH at 25 degC after combining 105 mL of 0.28 M strong base NaOH with 45 mL of 0.12 M strong acid HCl (assume additive volumes). Round to 2 decimal places."),
        # 2 HNO3 + KOH with L units
        ("alt_chem_1", 120, 0.30, 80, 0.10, "Combine 0.12 L of 0.30 M strong acid HNO3 with 0.08 L of 0.10 M strong base KOH at 25 degC (assume additive volumes and K_w = 1e-14). Find the resulting solution pH, rounded to 2 decimal places."),
        ("alt_chem_2", 50, 0.14, 150, 0.26, "Combine 0.15 L of 0.26 M KOH with 0.05 L of 0.14 M HNO3 at 25 degC (assume additive volumes and K_w = 1e-14). Calculate the pH rounded to 2 decimal places."),
    ]
    for sub, va, ma, vb, mb, prompt in alt_specs:
        c_net = (va * ma - vb * mb) / (va + vb)
        ph1 = _exact_ph_charge_balance(c_net)
        ph2 = 7.0 if abs(c_net) < 1e-15 else ((-math.log10(c_net)) if c_net > 0 else (14.0 + math.log10(-c_net)))
        rec = _make_stem_record(
            item_id=f"v3a-ph-alt-{sub}",
            family="v3a_ph_alt_boundary",
            family_group="ph_strong_acid_base_mix",
            sub_bucket=f"alt_boundary_{sub.split('_')[0]}",
            prompt=prompt,
            solver_val=ph1,
            verifier_val=ph2,
            unit=None,
            round_dp=2,
            seed=seed,
            params={"va_ml": va, "ma": ma, "vb_ml": vb, "mb": mb},
            expected_v3_applicable=True,
        )
        assert _add_unique(rec)

    # D. 4 out-of-scope applicability guards (V3 MUST return inconclusive; never mis-verify!)
    # 2 pOH target questions + 2 diprotic H2SO4 complete-dissociation questions
    oos_specs = [
        (
            "poh_1",
            "Mix 110 mL of 0.30 M HCl with 40 mL of 0.15 M NaOH at 25 degC (assume additive volumes and K_w = 1e-14). Find the resulting solution pOH, rounded to 2 decimal places.",
            14.0 - _exact_ph_charge_balance((110 * 0.30 - 40 * 0.15) / 150.0),
            14.0 + math.log10((110 * 0.30 - 40 * 0.15) / 150.0),
            {"va_ml": 110, "ma": 0.30, "vb_ml": 40, "mb": 0.15, "target": "pOH"},
        ),
        (
            "poh_2",
            "Mix 40 mL of 0.10 M HCl with 110 mL of 0.25 M NaOH at 25 degC (assume additive volumes and K_w = 1e-14). Find the resulting solution pOH, rounded to 2 decimal places.",
            -math.log10((110 * 0.25 - 40 * 0.10) / 150.0),
            14.0 - _exact_ph_charge_balance((40 * 0.10 - 110 * 0.25) / 150.0),
            {"va_ml": 40, "ma": 0.10, "vb_ml": 110, "mb": 0.25, "target": "pOH"},
        ),
        (
            "diprotic_1",
            "Mix 80 mL of 0.20 M H2SO4 (assume complete dissociation of both protons) with 60 mL of 0.15 M NaOH at 25 degC (assume additive volumes). Find the resulting solution pH, rounded to 2 decimal places.",
            -math.log10((2.0 * 80 * 0.20 - 60 * 0.15) / 140.0),
            _exact_ph_charge_balance((2.0 * 80 * 0.20 - 60 * 0.15) / 140.0),
            {"va_ml": 80, "ma": 0.20, "vb_ml": 60, "mb": 0.15, "acid": "H2SO4"},
        ),
        (
            "diprotic_2",
            "Mix 50 mL of 0.18 M H2SO4 (assume complete dissociation of both protons) with 100 mL of 0.10 M NaOH at 25 degC (assume additive volumes). Find the resulting solution pH, rounded to 2 decimal places.",
            -math.log10((2.0 * 50 * 0.18 - 100 * 0.10) / 150.0),
            _exact_ph_charge_balance((2.0 * 50 * 0.18 - 100 * 0.10) / 150.0),
            {"va_ml": 50, "ma": 0.18, "vb_ml": 100, "mb": 0.10, "acid": "H2SO4"},
        ),
    ]
    for sub, prompt, s_val, v_val, params in oos_specs:
        rec = _make_stem_record(
            item_id=f"v3a-ph-oos-{sub}",
            family="v3a_ph_out_of_scope",
            family_group="ph_strong_acid_base_mix",
            sub_bucket=f"oos_{sub.split('_')[0]}",
            prompt=prompt,
            solver_val=s_val,
            verifier_val=v_val,
            unit=None,
            round_dp=2,
            seed=seed,
            params=params,
            expected_v3_applicable=False,
        )
        assert _add_unique(rec)

    assert len(items) == 40
    return items


def _generate_series_40(seed: int, seen: set[str]) -> list[dict[str, Any]]:
    """Generate 40 fresh arithmetic/geometric/arithmetico-geometric series problems."""
    rng = random.Random(seed + 202)
    items: list[dict[str, Any]] = []

    def _add_unique(rec: dict[str, Any]) -> bool:
        norm = _norm_text(rec["prompt"])
        if norm in seen:
            return False
        seen.add(norm)
        items.append(rec)
        return True

    # A. 24 fresh arithmetico-geometric series (varying standard, reword, and minus-sign phrasing)
    ag_idx = 0
    while ag_idx < 24:
        a = rng.randint(1, 6)
        b = rng.randint(-6, 7)
        r = rng.choice((2, 3, -2, -3))
        n = rng.randint(6, 13) if abs(r) == 2 else rng.randint(5, 10)
        # Ensure exact fit in float64
        if max(abs(a), 1) * (n + 2) * (abs(r) ** (n + 2)) + max(abs(b), 1) * (abs(r) ** (n + 1)) >= (1 << 52):
            continue
        sum_kr = Fraction(r * (1 - (n + 1) * (r**n) + n * (r ** (n + 1))), (1 - r) ** 2)
        sum_r = Fraction(r * (r**n - 1), r - 1)
        ans = a * sum_kr + b * sum_r
        chk = sum(Fraction((a * k + b) * (r**k)) for k in range(1, n + 1))
        r_str = f"({r})" if r < 0 else str(r)
        style = ag_idx % 3
        if style == 0:
            prompt = f"Evaluate sum_{{k=1}}^{{{n}}} ({a}k + ({b})) * {r_str}^k. Give an exact integer."
            sub = "ag_standard"
        elif style == 1:
            prompt = f"Find the exact integer value of the finite sum over k = 1, ..., {n} of ({a}k + ({b})) * {r_str}^k."
            sub = "ag_reword"
        else:
            b_term = f"- {abs(b)}" if b < 0 else f"+ {b}"
            prompt = f"Evaluate sum_{{k=1}}^{{{n}}} ({a}k {b_term}) * {r_str}^k. Give an exact integer."
            sub = "ag_alt_sign"
        rec = _make_math_record(
            item_id=f"v3a-ser-ag-{ag_idx:03d}",
            family="fin_arith_geom_series",
            family_group="arith_geom_series",
            sub_bucket=sub,
            prompt=prompt,
            solver_val=ans,
            verifier_val=chk,
            seed=seed,
            params={"a": a, "b": b, "r": r, "n": n},
            expected_v3_applicable=True,
        )
        if _add_unique(rec):
            ag_idx += 1

    # B. 6 pure finite arithmetic series (3 summation + 3 prose)
    for i in range(6):
        if i < 3:
            a = rng.randint(2, 9)
            b = rng.randint(-12, 15)
            n = rng.randint(15, 45)
            ans = Fraction(a * n * (n + 1) // 2 + b * n)
            chk = sum(Fraction(a * k + b) for k in range(1, n + 1))
            b_term = f"- {abs(b)}" if b < 0 else f"+ {b}"
            prompt = f"Evaluate sum_{{k=1}}^{{{n}}} ({a}k {b_term}). Give an exact integer."
            params = {"a": a, "b": b, "n": n}
            sub = "pure_arith_sum"
        else:
            a1 = rng.randint(-15, 25)
            d = rng.choice((-7, -5, -3, 3, 4, 6, 8, 9))
            n = rng.randint(18, 50)
            ans = Fraction(n * (2 * a1 + (n - 1) * d), 2)
            chk = sum(Fraction(a1 + k * d) for k in range(n))
            prompt = (
                f"An arithmetic series has first term {a1} and common difference {d}. "
                f"Find the sum of the first {n} terms as an exact integer."
            )
            params = {"a1": a1, "d": d, "n": n}
            sub = "pure_arith_prose"
        rec = _make_math_record(
            item_id=f"v3a-ser-ap-{i:03d}",
            family="v3a_pure_arith_series",
            family_group="arith_geom_series",
            sub_bucket=sub,
            prompt=prompt,
            solver_val=ans,
            verifier_val=chk,
            seed=seed,
            params=params,
            expected_v3_applicable=True,
        )
        assert _add_unique(rec)

    # C. 6 pure finite geometric series (3 summation + 3 prose)
    for i in range(6):
        if i < 3:
            a = rng.randint(2, 7)
            r = rng.choice((2, 3, -2, -3))
            n = rng.randint(6, 11) if abs(r) == 2 else rng.randint(5, 8)
            ans = Fraction(a * (r**n - 1), r - 1)
            chk = sum(Fraction(a * (r ** (k - 1))) for k in range(1, n + 1))
            r_str = f"({r})" if r < 0 else str(r)
            prompt = f"Evaluate sum_{{k=1}}^{{{n}}} {a} * {r_str}^(k-1). Give an exact integer."
            params = {"a": a, "r": r, "n": n}
            sub = "pure_geom_sum"
        else:
            a1 = rng.randint(2, 9)
            r = rng.choice((2, 3, -2, -3))
            n = rng.randint(6, 11) if abs(r) == 2 else rng.randint(5, 8)
            ans = Fraction(a1 * (r**n - 1), r - 1)
            chk = sum(Fraction(a1 * (r**k)) for k in range(n))
            prompt = (
                f"A geometric series has first term a_1 = {a1} and common ratio r = {r}. "
                f"Compute the sum of the first {n} terms as an exact integer."
            )
            params = {"a1": a1, "r": r, "n": n}
            sub = "pure_geom_prose"
        rec = _make_math_record(
            item_id=f"v3a-ser-gp-{i:03d}",
            family="v3a_pure_geom_series",
            family_group="arith_geom_series",
            sub_bucket=sub,
            prompt=prompt,
            solver_val=ans,
            verifier_val=chk,
            seed=seed,
            params=params,
            expected_v3_applicable=True,
        )
        assert _add_unique(rec)

    # D. 2 boundary r=1 arithmetico-geometric cases (V3-applicable) + 2 modular applicability-guard cases (V3-inconclusive)
    for i, (a, b, n) in enumerate([(3, -5, 25), (4, 7, 30)]):
        ans = Fraction(a * n * (n + 1) // 2 + b * n)
        chk = sum(Fraction((a * k + b) * (1**k)) for k in range(1, n + 1))
        prompt = f"Evaluate sum_{{k=1}}^{{{n}}} ({a}k + ({b})) * 1^k. Give an exact integer."
        rec = _make_math_record(
            item_id=f"v3a-ser-r1-{i:03d}",
            family="v3a_series_r1_boundary",
            family_group="arith_geom_series",
            sub_bucket="boundary_r1",
            prompt=prompt,
            solver_val=ans,
            verifier_val=chk,
            seed=seed,
            params={"a": a, "b": b, "r": 1, "n": n},
            expected_v3_applicable=True,
        )
        assert _add_unique(rec)

    for i, (a, b, r, n, mod) in enumerate([(2, 3, 2, 12, 100), (3, -1, 3, 9, 97)]):
        exact = sum((a * k + b) * (r**k) for k in range(1, n + 1))
        rem = Fraction(exact % mod)
        sum_kr = (r * (1 - (n + 1) * (r**n) + n * (r ** (n + 1)))) // ((1 - r) ** 2)
        sum_r = (r * (r**n - 1)) // (r - 1)
        chk = Fraction((a * sum_kr + b * sum_r) % mod)
        prompt = f"Evaluate sum_{{k=1}}^{{{n}}} ({a}k + ({b})) * {r}^k mod {mod}. Give the exact remainder as an integer in [0, {mod - 1}]."
        rec = _make_math_record(
            item_id=f"v3a-ser-oos-mod-{i:03d}",
            family="v3a_series_out_of_scope",
            family_group="arith_geom_series",
            sub_bucket="oos_modular",
            prompt=prompt,
            solver_val=rem,
            verifier_val=chk,
            seed=seed,
            params={"a": a, "b": b, "r": r, "n": n, "mod": mod},
            expected_v3_applicable=False,
        )
        assert _add_unique(rec)

    assert len(items) == 40
    return items


def _generate_unaffected_40(seed: int, seen: set[str]) -> list[dict[str, Any]]:
    """Generate 40 fresh unaffected math (20) + STEM (20) control problems."""
    items: list[dict[str, Any]] = []
    math_fams = (
        "fin_modular_power_sum",
        "fin_polynomial_definite_integral",
        "fin_poly_derivative_tangent",
        "fin_linear_system_3x3",
        "fin_gcd_lcm_divisor_count",
    )
    stem_fams = (
        "fin_rc_circuit_transient",
        "fin_stoichiometry_limiting_reagent",
        "fin_elastic_collision_1d",
        "fin_carnot_heat_engine",
        "fin_doppler_wave_acoustics",
    )
    rng_m = random.Random(seed + 303)
    for fam in math_fams:
        gen_fn = eval_suite.FINAL_MATH_GENERATORS[fam]
        made = 0
        while made < 4:
            raw = gen_fn(rng_m, reword=(made % 2 == 1))
            norm = _norm_text(str(raw["prompt"]))
            if norm in seen:
                continue
            seen.add(norm)
            it = _make_math_record(
                item_id=f"v3a-ctrl-math-{fam}-{made:03d}",
                family=fam,
                family_group="unaffected_control",
                sub_bucket=f"control_math_{fam}",
                prompt=str(raw["prompt"]),
                solver_val=Fraction(raw["solver_answer"]),
                verifier_val=Fraction(raw["verifier_answer"]),
                seed=seed + 303,
                params=raw["params"],
                expected_v3_applicable=True,
            )
            items.append(it)
            made += 1

    rng_s = random.Random(seed + 404)
    for fam in stem_fams:
        gen_fn = eval_suite.FINAL_STEM_GENERATORS[fam]
        made = 0
        while made < 4:
            raw = gen_fn(rng_s, reword=(made % 2 == 1))
            norm = _norm_text(str(raw["prompt"]))
            if norm in seen:
                continue
            seen.add(norm)
            it = _make_stem_record(
                item_id=f"v3a-ctrl-stem-{fam}-{made:03d}",
                family=fam,
                family_group="unaffected_control",
                sub_bucket=f"control_stem_{fam}",
                prompt=str(raw["prompt"]),
                solver_val=float(raw["solver_answer"]),
                verifier_val=float(raw["verifier_answer"]),
                unit=raw.get("unit"),
                round_dp=int(raw["round_dp"]),
                seed=seed + 404,
                params=raw["params"],
                expected_v3_applicable=True,
            )
            items.append(it)
            made += 1

    assert len(items) == 40
    return items


def _collect_public_screening_texts() -> dict[str, set[str]]:
    """Collect normalized prompt texts from public dev suites & non-gold supplementary blind datasets."""
    corpora: dict[str, set[str]] = {}
    cal72 = eval_suite.generate_cal72(seed=eval_suite.CAL72_DEV_SEED)
    corpora["cal72_dev"] = {_norm_text(str(it["prompt"])) for it in cal72}
    cal36 = eval_suite.generate_cal72(seed=2026121136)
    corpora["cal36_dev_seed"] = {_norm_text(str(it["prompt"])) for it in cal36}

    for label, rel in (
        ("s4_blind", "artifacts/supp_20261211/s4/_inputs/s4_advmath_200_inference_blind.jsonl"),
        ("s5a_blind", "artifacts/supp_20261211/s5a/_inputs/s5a_inference_blind.jsonl"),
        ("s2_blind", "artifacts/supp_20261211/s2/_inputs/gi2_mmlu_pro_700_inference_blind.jsonl"),
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            texts = set()
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                pr = str(obj.get("prompt") or "")
                if pr:
                    texts.add(_norm_text(pr))
            corpora[label] = texts
    return corpora


def build_dataset(*, seed: int = DEFAULT_SEED, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """Build 120-item fresh V3-A validation set strictly outside Git, returning aggregate metadata only."""
    if _is_inside_repo(out_dir):
        raise ValueError(f"Refusing to write V3-A validation dataset inside Git repo: {out_dir}")

    public_corpora = _collect_public_screening_texts()
    seen: set[str] = set()
    for texts in public_corpora.values():
        seen.update(texts)

    ph_40 = _generate_ph_40(seed, seen)
    ser_40 = _generate_series_40(seed, seen)
    ctrl_40 = _generate_unaffected_40(seed, seen)
    gold_items = ph_40 + ser_40 + ctrl_40
    assert len(gold_items) == 120

    # Verify zero normalized overlap with screened public corpora
    overlap_counts: dict[str, int] = {}
    new_norms = {_norm_text(str(it["prompt"])) for it in gold_items}
    assert len(new_norms) == 120, "Duplicate prompt detected inside fresh 120-item set"
    for name, corpus in public_corpora.items():
        overlap_counts[name] = len(new_norms & corpus)
        assert overlap_counts[name] == 0, f"Overlap found with {name}: {overlap_counts[name]}"

    blind_items = [_make_blind_item(it) for it in gold_items]

    out_dir.mkdir(parents=True, exist_ok=True)
    blind_path = out_dir / "v3a_inference_blind.jsonl"
    gold_path = out_dir / "v3a_owner_gold.jsonl"
    blind_bytes = ("\n".join(json.dumps(x, ensure_ascii=False) for x in blind_items) + "\n").encode("utf-8")
    gold_bytes = ("\n".join(json.dumps(x, ensure_ascii=False) for x in gold_items) + "\n").encode("utf-8")
    blind_path.write_bytes(blind_bytes)
    gold_path.write_bytes(gold_bytes)

    meta = {
        "schema": "edgethink.v3a_validation_dataset_meta.v1",
        "generator_version": GENERATOR_VERSION,
        "seed": int(seed),
        "n_total": len(gold_items),
        "counts_by_family_group": dict(Counter(str(it["family_group"]) for it in gold_items)),
        "counts_by_domain": dict(Counter(str(it["domain"]) for it in gold_items)),
        "counts_by_sub_bucket": dict(Counter(str(it["sub_bucket"]) for it in gold_items)),
        "counts_by_expected_v3_applicable": dict(Counter(str(bool(it["expected_v3_applicable"])) for it in gold_items)),
        "screened_public_corpora_sizes": {k: len(v) for k, v in public_corpora.items()},
        "screened_public_overlap_counts": overlap_counts,
        "blind_path": str(blind_path.resolve()),
        "blind_bytes": len(blind_bytes),
        "blind_sha256": hashlib.sha256(blind_bytes).hexdigest(),
        "gold_path": str(gold_path.resolve()),
        "gold_bytes": len(gold_bytes),
        "gold_sha256": hashlib.sha256(gold_bytes).hexdigest(),
        "gold_exposed_or_printed": False,
        "isolation_disclosure": (
            "Automated deterministic construction generated v3a_owner_gold.jsonl programmatically strictly "
            "outside Git without inspecting or printing any gold answer; only v3a_inference_blind.jsonl "
            "enters HF Jobs (procedural isolation rather than separate-machine technical isolation)."
        ),
    }
    meta_path = out_dir / "v3a_dataset_manifest.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build 120-item fresh V3-A validation set strictly outside Git.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args(argv)
    meta = build_dataset(seed=args.seed, out_dir=args.out_dir)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
