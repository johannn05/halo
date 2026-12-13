"""Versioned V3-A deterministic verifier fixing pH-mixture and series false final confirmations.

Preserves all frozen V2 modules (``verified_solver.py``, ``edgethink_live_runner.py``,
``edgethink_eval_suite.py``, ``wave_g_verify.py``, and frozen B1-R v2 policies) byte-for-byte.
Reuses frozen ``verified_solver.ToolExecutor`` / ``_BASETEN_FIXED_RUNNER`` (zero arbitrary code
execution) and delegates all unaffected problem families verbatim to V2.

Fixes strictly two root-caused false-confirmation defects observed in Final-300 diagnostics:
1. Strong acid/base mixture pH: replaces inflated V2 tolerance (``rel_tol=0.015, abs_tol=0.03``)
   with prompt-visible rounding-aware 3-zone soundness (confirm / inconclusive / falsify), exact
   water-autoionization charge balance (handling equivalence point cleanly), explicit applicability
   guards (rejecting pOH, weak/polyprotic acids/bases, non-25 degC / non-1e-14 K_w, multi-part),
   and unit-aware candidate parsing.
2. Finite arithmetic, geometric, and arithmetico-geometric series: replaces V2's ``1e-3`` relative
   tolerance on exact-integer sums with exact integer equality (zero tolerance), IEEE-754 exact
   representability guarding (``< 2**52`` -> inconclusive on overflow), explicit applicability
   guards (rejecting infinite/modular/multi-part sums), and support for alternate phrasings.
"""

from __future__ import annotations

import dataclasses
import math
import re
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import edgethink_eval_suite as eval_suite  # noqa: E402
import edgethink_live_runner as v2_runner  # noqa: E402
import verified_solver as vs  # noqa: E402
import wave_g_verify as wgv  # noqa: E402

VERIFIER_VERSION = "v3a"
VERDICT_CONFIRMED = "confirmed"
VERDICT_FALSIFIED = "falsified"
VERDICT_INCONCLUSIVE = "inconclusive"

_FLOAT64_EXACT_INT_LIMIT = 1 << 52
_PH_CONFIRM_ABS_CAP = 0.05
_PH_CONFIRM_REL_TOL = 0.0095
_PH_FALSIFY_REL_TOL = 0.01

# Applicability & prompt-structure guards (strictly blind, prompt-text only)
_MULTIPART_RE = re.compile(r"\b(then find|and also|part\s*\(?b\)?|sum of both)\b", re.IGNORECASE)
_ROUND_DP_RE = re.compile(r"\bround(?:ed)?\s+to\s+(\d+)\s+decimal\s+places?\b|\bto\s+(\d+)\s+decimal\s+places?\b", re.IGNORECASE)

# --- Strong acid / strong base pH patterns ---
_PH_PROMPT_CUE_RE = re.compile(
    r"\b(?:pH|pOH|HCl|HBr|HI|HNO3|HClO4|H2SO4|NaOH|KOH|LiOH|Ba\(OH\)2|Ca\(OH\)2|strong\s+acid|strong\s+base)\b",
    re.IGNORECASE,
)
_PH_TARGET_RE = re.compile(r"\bpH\b")
_PH_DISALLOWED_TARGET_RE = re.compile(
    r"\b(?:find|calculate|compute|determine|what\s+is)\s+(?:the\s+)?(?:resulting\s+)?(?:solution\s+)?"
    r"(?:pOH|\[H\+?\]|\[OH-?\]|hydronium|hydroxide|moles|molarity|concentration|mass)\b|\bpOH\b",
    re.IGNORECASE,
)
_PH_UNSUPPORTED_CHEM_RE = re.compile(
    r"\b(?:H2SO4|H3PO4|H2CO3|HNO2|HF|CH3COOH|HCOOH|acetic|formic|NH3|ammonia|"
    r"Ba\(OH\)2|Ca\(OH\)2|Sr\(OH\)2|Mg\(OH\)2|weak\s+acid|weak\s+base|pK_?[ab]|K_?[ab]\s*=|buffer)\b",
    re.IGNORECASE,
)
_TEMP_C_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:degC|°C|degrees?\s*C(?:elsius)?)\b", re.IGNORECASE)
_TEMP_K_RE = re.compile(r"\bat\s+(\d+(?:\.\d+)?)\s*K\b")
_KW_RE = re.compile(r"\bK_?w\s*=\s*([0-9.]+(?:e[+-]?\d+|\s*\*\s*10\^\{?-?\d+\}?|10\^\{?-?\d+\}?))", re.IGNORECASE)

_STRONG_ACID_CLAUSE = (
    r"(?P<va>\d+(?:\.\d+)?)\s*(?P<ua>mL|L)\s+of\s+(?P<ma>\d+(?:\.\d+)?)\s*(?:M|mol/L)\s+"
    r"(?:(?:aqueous|monoprotic)\s+)?(?:strong\s+(?:monoprotic\s+)?acid\s+)?(?P<acid>HCl|HBr|HI|HNO3|HClO4)\b"
)
_STRONG_BASE_CLAUSE = (
    r"(?P<vb>\d+(?:\.\d+)?)\s*(?P<ub>mL|L)\s+of\s+(?P<mb>\d+(?:\.\d+)?)\s*(?:M|mol/L)\s+"
    r"(?:(?:aqueous|monobasic)\s+)?(?:strong\s+(?:monobasic\s+)?base\s+)?(?P<base>NaOH|KOH|LiOH)\b"
)
_PH_ACID_THEN_BASE_RE = re.compile(
    _STRONG_ACID_CLAUSE + r"[\s\S]{0,60}?(?:with|and|to)\s+" + _STRONG_BASE_CLAUSE,
    re.IGNORECASE,
)
_PH_BASE_THEN_ACID_RE = re.compile(
    _STRONG_BASE_CLAUSE + r"[\s\S]{0,60}?(?:with|and|to)\s+" + _STRONG_ACID_CLAUSE,
    re.IGNORECASE,
)

# --- Arithmetic / geometric / arithmetico-geometric series patterns ---
_SERIES_PROMPT_CUE_RE = re.compile(
    r"(?:sum_\{k=|over\s+k\s*=\s*1|from\s+k\s*=\s*1|\barithmetic\s+(?:series|progression)\b|"
    r"\bgeometric\s+(?:series|progression)\b|\barithmetico-?geometric\b)",
    re.IGNORECASE,
)
_SERIES_DISALLOWED_RE = re.compile(
    r"(?:\\infty|\binfinity\b|\binfinite\s+(?:series|sum|geometric)\b|\bmod\b|\bmodulo\b|\bremainder\b)",
    re.IGNORECASE,
)
_AG_SERIES_V3_RE = re.compile(
    r"(?:sum_\{k=1\}\^\{(\d+)\}|(?:over|from)\s+k\s*=\s*1\s*(?:,\s*\.\.\.,\s*|to\s+)(\d+)\s+of)\s*"
    r"\(\s*(-?\d+)\s*\*?\s*k\s*([+-])\s*\(?\s*(-?\d+)\s*\)?\s*\)\s*\*?\s*\(?\s*(-?\d+)\s*\)?\s*\^\s*k\b",
    re.IGNORECASE,
)
_PURE_ARITH_SUM_RE = re.compile(
    r"(?:sum_\{k=1\}\^\{(\d+)\}|(?:over|from)\s+k\s*=\s*1\s*(?:,\s*\.\.\.,\s*|to\s+)(\d+)\s+of)\s*"
    r"\(\s*(-?\d+)\s*\*?\s*k\s*([+-])\s*\(?\s*(-?\d+)\s*\)?\s*\)(?!\s*\*?\s*\(?-?\d+\)?\s*\^)",
    re.IGNORECASE,
)
_PURE_GEOM_SUM_K_RE = re.compile(
    r"(?:sum_\{k=(0|1)\}\^\{(\d+)\}|(?:over|from)\s+k\s*=\s*(0|1)\s*(?:,\s*\.\.\.,\s*|to\s+)(\d+)\s+of)\s*"
    r"(?:(-?\d+)\s*\*\s*)?\(?\s*(-?\d+)\s*\)?\s*\^\s*(?:\(\s*k\s*-\s*1\s*\)|k\b)",
    re.IGNORECASE,
)
_ARITH_PROSE_RE = re.compile(
    r"arithmetic\s+(?:series|progression)[\s\S]{0,120}?"
    r"first\s+term\s*(?:a_?1\s*=\s*|of\s*|=\s*)?(-?\d+)[\s\S]{0,80}?"
    r"common\s+difference\s*(?:d\s*=\s*|of\s*|=\s*)?(-?\d+)[\s\S]{0,120}?"
    r"(?:first\s+(\d+)\s+terms|n\s*=\s*(\d+)\s+terms)",
    re.IGNORECASE,
)
_GEOM_PROSE_RE = re.compile(
    r"geometric\s+(?:series|progression)[\s\S]{0,120}?"
    r"first\s+term\s*(?:a_?1\s*=\s*|of\s*|=\s*)?(-?\d+)[\s\S]{0,80}?"
    r"common\s+ratio\s*(?:r\s*=\s*|of\s*|=\s*)?(-?\d+)[\s\S]{0,120}?"
    r"(?:first\s+(\d+)\s+terms|n\s*=\s*(\d+)\s+terms)",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class V3VerificationSpec:
    """One deterministic blind verification plan with explicit 3-way verdict evaluator."""

    rule_id: str
    call: vs.ToolCall
    evaluate: Callable[[Any], str]
    scope: str
    origin: str  # "v3a_patched" | "v2_delegated"


def _extract_prompt_dp(prompt: str) -> Optional[int]:
    m = _ROUND_DP_RE.search(prompt)
    if not m:
        return None
    raw = m.group(1) or m.group(2)
    try:
        dp = int(raw)
        return dp if 0 <= dp <= 8 else None
    except (TypeError, ValueError):
        return None


def _parse_exact_integer_candidate(key: Optional[str]) -> tuple[Optional[int], bool]:
    """Parse an exact-integer candidate strictly without destructive regex stripping.

    Returns ``(int_value, is_numeric_non_integer)``:
    - ``(k, False)``: candidate is cleanly an exact integer ``k``.
    - ``(None, True)``: candidate is a valid finite non-integer number (provably wrong for an integer question).
    - ``(None, False)``: candidate is unparseable / ambiguous (return inconclusive).
    """
    if not key or not isinstance(key, str):
        return None, False
    cleaned = key.strip()
    cleaned = re.sub(r"^\\(?:text|mathrm|mathbf)\{([^}]*)\}$", r"\1", cleaned).strip()
    cleaned = cleaned.replace("$", "").replace("−", "-").strip()
    if not cleaned:
        return None, False
    # Strip standard thousands separators only when properly formatted (e.g. -1,234,567)
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+", cleaned):
        cleaned = cleaned.replace(",", "")
    if re.fullmatch(r"[+-]?\d+", cleaned):
        return int(cleaned), False
    # Exact fraction form like 49206/1 or -12/3
    frac_m = re.fullmatch(r"([+-]?\d+)\s*/\s*([+-]?\d+)", cleaned)
    if frac_m:
        num, den = int(frac_m.group(1)), int(frac_m.group(2))
        if den == 0:
            return None, False
        f = Fraction(num, den)
        if f.denominator == 1:
            return int(f.numerator), False
        return None, True
    # Explicit decimal form like 49206.0 or 49206.5
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", cleaned):
        try:
            f = Fraction(cleaned)
        except (ValueError, ZeroDivisionError):
            return None, False
        if f.denominator == 1:
            return int(f.numerator), False
        return None, True
    return None, False


def _parse_dimensionless_quantity(key: Optional[str]) -> tuple[Optional[float], str]:
    """Parse a dimensionless STEM answer via ``wave_g_verify.answer_quantities``.

    Returns ``(float_value, status)`` where status is ``"ok"``, ``"incompatible_unit"``, or ``"unparseable"``.
    """
    if not key or not isinstance(key, str):
        return None, "unparseable"
    entries, _reason = wgv.answer_quantities(key.strip())
    if len(entries) != 1:
        return None, "unparseable"
    entry = entries[0]
    p_unit = entry["parsed_unit"]
    if p_unit["status"] in ("none", "descriptor"):
        val = float(entry["value"])
        if not math.isfinite(val):
            return None, "unparseable"
        return val, "ok"
    if p_unit["status"] == "recognized" and p_unit["dims"] == wgv._NONE and p_unit["factor"] != 1.0:
        val = float(entry["value"]) * float(p_unit["factor"])
        return (val, "ok") if math.isfinite(val) else (None, "unparseable")
    return None, "incompatible_unit"


def _is_standard_25c_kw(prompt: str) -> bool:
    for m in _TEMP_C_RE.finditer(prompt):
        if abs(float(m.group(1)) - 25.0) > 1e-6:
            return False
    for m in _TEMP_K_RE.finditer(prompt):
        if abs(float(m.group(1)) - 298.15) > 0.2:
            return False
    for m in _KW_RE.finditer(prompt):
        kw_str = m.group(1).lower().replace(" ", "").replace("{", "").replace("}", "")
        if kw_str not in ("1e-14", "1.0e-14", "1.00e-14", "10^-14", "1*10^-14", "1.0*10^-14"):
            return False
    return True


def _extract_ph_v3_spec(prompt: str, candidate: v2_runner.CandidateTrace) -> tuple[bool, Optional[V3VerificationSpec]]:
    """Claim any strong acid/base pH prompt and return a sound 3-zone spec (or inconclusive).

    Returns ``(claimed, spec)``: when ``claimed=True`` and ``spec=None``, callers MUST return
    inconclusive and MUST NOT fall back to V2's permissive pH rule.
    """
    if not _PH_PROMPT_CUE_RE.search(prompt):
        return False, None
    m_ab = _PH_ACID_THEN_BASE_RE.search(prompt)
    m_ba = _PH_BASE_THEN_ACID_RE.search(prompt) if not m_ab else None
    if not (m_ab or m_ba):
        # Only claim if prompt actually mentions HCl+NaOH style mixture so non-mixture prompts aren't shadowed
        if re.search(r"\bpH\b", prompt) and re.search(r"\b(?:HCl|NaOH|acid|base)\b", prompt, re.IGNORECASE):
            return True, None
        return False, None

    # Applicability checks: fail safe to inconclusive rather than mis-verifying out-of-scope chemistry
    if not _PH_TARGET_RE.search(prompt):
        return True, None
    if _PH_DISALLOWED_TARGET_RE.search(prompt):
        return True, None
    if _PH_UNSUPPORTED_CHEM_RE.search(prompt):
        return True, None
    if _MULTIPART_RE.search(prompt):
        return True, None
    if not _is_standard_25c_kw(prompt):
        return True, None

    m = m_ab or m_ba
    assert m is not None
    va = float(m.group("va")) * (1000.0 if m.group("ua").lower() == "l" else 1.0)
    ma = float(m.group("ma"))
    vb = float(m.group("vb")) * (1000.0 if m.group("ub").lower() == "l" else 1.0)
    mb = float(m.group("mb"))
    if not (va > 0.0 and vb > 0.0 and ma >= 0.0 and mb >= 0.0):
        return True, None

    cand_val, parse_status = _parse_dimensionless_quantity(candidate.extracted_key)
    if parse_status == "unparseable":
        return True, None

    # Exact charge-balance quadratic with Kw = 1e-14 (smooth across equivalence point pH=7.0 and ultra-dilute regimes)
    if va * ma >= vb * mb:
        c_net = f"(({va}*{ma}-{vb}*{mb})/({va}+{vb}))"
        expr = f"-log10(({c_net} + sqrt(({c_net})**2 + 4e-14)) / 2)"
    else:
        c_net = f"(({vb}*{mb}-{va}*{ma})/({va}+{vb}))"
        expr = f"14 + log10(({c_net} + sqrt(({c_net})**2 + 4e-14)) / 2)"

    dp = _extract_prompt_dp(prompt)
    half_ulp = (0.5 * (10.0 ** (-dp))) if dp is not None else 0.005

    def _eval_ph(out: Any) -> str:
        if parse_status == "incompatible_unit":
            return VERDICT_FALSIFIED
        assert cand_val is not None
        ref = float(out["result"])
        if not math.isfinite(ref):
            return VERDICT_INCONCLUSIVE
        if cand_val < -2.0 or cand_val > 16.0:
            return VERDICT_FALSIFIED
        ref_dp = round(ref, dp) if dp is not None else ref

        confirm_tol_dp = min(_PH_CONFIRM_ABS_CAP, max(half_ulp * (1.0 + 1e-9), _PH_CONFIRM_REL_TOL * abs(ref_dp)))
        confirm_tol_raw = min(_PH_CONFIRM_ABS_CAP, max(half_ulp * (1.0 + 1e-9), _PH_CONFIRM_REL_TOL * abs(ref)))
        if abs(cand_val - ref_dp) <= confirm_tol_dp and abs(cand_val - ref) <= confirm_tol_raw:
            return VERDICT_CONFIRMED

        falsify_tol_dp = max(half_ulp, _PH_FALSIFY_REL_TOL * abs(ref_dp)) * (1.0 + 1e-6)
        falsify_tol_raw = max(half_ulp, _PH_FALSIFY_REL_TOL * abs(ref)) * (1.0 + 1e-6)
        if abs(cand_val - ref_dp) > falsify_tol_dp and abs(cand_val - ref) > falsify_tol_raw:
            return VERDICT_FALSIFIED

        # Narrow rounding-boundary or sloppy-basic-pH band: abstain cleanly rather than false confirm / false falsify
        return VERDICT_INCONCLUSIVE

    return True, V3VerificationSpec(
        rule_id="v3a_ph_strong_acid_base_mix",
        call=vs.ToolCall("arithmetic", {"expression": expr}),
        evaluate=_eval_ph,
        scope=v2_runner.VERIFIER_SCOPE_FINAL,
        origin="v3a_patched",
    )


def _exact_int_evaluator(cand_int: Optional[int], is_non_int: bool) -> Callable[[Any], str]:
    def _eval(out: Any) -> str:
        ref = float(out["result"])
        if not math.isfinite(ref) or abs(ref) >= _FLOAT64_EXACT_INT_LIMIT or ref != round(ref):
            return VERDICT_INCONCLUSIVE
        if is_non_int:
            return VERDICT_FALSIFIED
        if cand_int is None:
            return VERDICT_INCONCLUSIVE
        return VERDICT_CONFIRMED if cand_int == int(round(ref)) else VERDICT_FALSIFIED

    return _eval


def _extract_series_v3_spec(prompt: str, candidate: v2_runner.CandidateTrace) -> tuple[bool, Optional[V3VerificationSpec]]:
    """Claim finite arithmetic/geometric/arithmetico-geometric series prompts with exact-integer checks.

    Returns ``(claimed, spec)``: when ``claimed=True`` and ``spec=None``, callers MUST return
    inconclusive and MUST NOT fall back to V2's ``1e-3`` relative tolerance rule.
    """
    if not _SERIES_PROMPT_CUE_RE.search(prompt):
        return False, None

    # Do not shadow telescoping rational sums handled by V2 rule 10
    if v2_runner._TELESCOPE_RE.search(prompt):
        return False, None

    if _SERIES_DISALLOWED_RE.search(prompt) or _MULTIPART_RE.search(prompt):
        return True, None

    cand_int, is_non_int = _parse_exact_integer_candidate(candidate.extracted_key)
    if cand_int is None and not is_non_int:
        # Check if this is actually a series prompt we own before returning inconclusive
        if (
            _AG_SERIES_V3_RE.search(prompt)
            or _PURE_ARITH_SUM_RE.search(prompt)
            or _PURE_GEOM_SUM_K_RE.search(prompt)
            or _ARITH_PROSE_RE.search(prompt)
            or _GEOM_PROSE_RE.search(prompt)
        ):
            return True, None
        return False, None

    # 1. Arithmetico-geometric finite series: sum_{k=1}^{n} (a*k + b) * r^k
    ag = _AG_SERIES_V3_RE.search(prompt)
    if ag:
        n_ag = int(ag.group(1) or ag.group(2))
        a_ag = int(ag.group(3))
        sign_b = -1 if ag.group(4) == "-" else 1
        b_ag = sign_b * int(ag.group(5))
        r_ag = int(ag.group(6))
        if not (1 <= n_ag <= 100):
            return True, None
        if r_ag == 0:
            expr = "0"
        elif r_ag == 1:
            if abs(a_ag) * n_ag * (n_ag + 1) + abs(b_ag) * n_ag >= _FLOAT64_EXACT_INT_LIMIT:
                return True, None
            expr = f"({a_ag})*({n_ag})*({n_ag}+1)/2 + ({b_ag})*({n_ag})"
        else:
            # Strict float64 exact-integer representability bound on all intermediate closed-form terms
            try:
                max_interm = (
                    max(abs(a_ag), 1) * (n_ag + 2) * (abs(r_ag) ** (n_ag + 2))
                    + max(abs(b_ag), 1) * (abs(r_ag) ** (n_ag + 1))
                )
            except OverflowError:
                return True, None
            if max_interm >= _FLOAT64_EXACT_INT_LIMIT:
                return True, None
            expr = (
                f"({a_ag})*(({r_ag})*(1-({n_ag}+1)*({r_ag})**{n_ag}+{n_ag}*({r_ag})**({n_ag}+1))/((1-({r_ag}))**2))"
                f" + ({b_ag})*(({r_ag})*(({r_ag})**{n_ag}-1)/(({r_ag})-1))"
            )
        return True, V3VerificationSpec(
            rule_id="v3a_arith_geom_series_exact",
            call=vs.ToolCall("arithmetic", {"expression": expr}),
            evaluate=_exact_int_evaluator(cand_int, is_non_int),
            scope=v2_runner.VERIFIER_SCOPE_FINAL,
            origin="v3a_patched",
        )

    # 2. Pure finite arithmetic series (summation notation): sum_{k=1}^{n} (a*k + b)
    pa = _PURE_ARITH_SUM_RE.search(prompt)
    if pa:
        n_a = int(pa.group(1) or pa.group(2))
        a_a = int(pa.group(3))
        sign_b = -1 if pa.group(4) == "-" else 1
        b_a = sign_b * int(pa.group(5))
        if not (1 <= n_a <= 100000):
            return True, None
        if abs(a_a) * n_a * (n_a + 1) + abs(b_a) * n_a >= _FLOAT64_EXACT_INT_LIMIT:
            return True, None
        expr = f"({a_a})*({n_a})*({n_a}+1)/2 + ({b_a})*({n_a})"
        return True, V3VerificationSpec(
            rule_id="v3a_pure_arith_series_exact",
            call=vs.ToolCall("arithmetic", {"expression": expr}),
            evaluate=_exact_int_evaluator(cand_int, is_non_int),
            scope=v2_runner.VERIFIER_SCOPE_FINAL,
            origin="v3a_patched",
        )

    # 3. Pure finite geometric series (summation notation): sum_{k=k0}^{n} a * r^k or a * r^(k-1)
    pg = _PURE_GEOM_SUM_K_RE.search(prompt)
    if pg:
        k0 = int(pg.group(1) or pg.group(3))
        n_g = int(pg.group(2) or pg.group(4))
        a_g = int(pg.group(5)) if pg.group(5) is not None else 1
        r_g = int(pg.group(6))
        uses_km1 = bool(re.search(r"\^\s*\(\s*k\s*-\s*1\s*\)", pg.group(0), re.IGNORECASE))
        if n_g < k0 or (n_g - k0 + 1) > 100:
            return True, None
        if uses_km1 and k0 == 0:
            return True, None  # Fractional r^-1 term -> not guaranteed integer
        n_terms = n_g - k0 + 1
        first_exp = (k0 - 1) if uses_km1 else k0
        if r_g == 0:
            expr = f"{a_g}" if first_exp == 0 else "0"
        elif r_g == 1:
            if abs(a_g) * n_terms >= _FLOAT64_EXACT_INT_LIMIT:
                return True, None
            expr = f"({a_g})*({n_terms})"
        else:
            if max(abs(a_g), 1) * (abs(r_g) ** (first_exp + n_terms + 1)) >= _FLOAT64_EXACT_INT_LIMIT:
                return True, None
            first_term = f"({a_g})*(({r_g})**{first_exp})"
            expr = f"{first_term}*((({r_g})**{n_terms})-1)/(({r_g})-1)"
        return True, V3VerificationSpec(
            rule_id="v3a_pure_geom_series_exact",
            call=vs.ToolCall("arithmetic", {"expression": expr}),
            evaluate=_exact_int_evaluator(cand_int, is_non_int),
            scope=v2_runner.VERIFIER_SCOPE_FINAL,
            origin="v3a_patched",
        )

    # 4. Pure finite arithmetic series (prose form)
    ap = _ARITH_PROSE_RE.search(prompt)
    if ap:
        a1, d = int(ap.group(1)), int(ap.group(2))
        n_terms = int(ap.group(3) or ap.group(4))
        if not (1 <= n_terms <= 100000):
            return True, None
        if n_terms * (2 * abs(a1) + n_terms * abs(d)) >= _FLOAT64_EXACT_INT_LIMIT:
            return True, None
        expr = f"({n_terms})*(2*({a1}) + ({n_terms}-1)*({d}))/2"
        return True, V3VerificationSpec(
            rule_id="v3a_arith_series_prose_exact",
            call=vs.ToolCall("arithmetic", {"expression": expr}),
            evaluate=_exact_int_evaluator(cand_int, is_non_int),
            scope=v2_runner.VERIFIER_SCOPE_FINAL,
            origin="v3a_patched",
        )

    # 5. Pure finite geometric series (prose form)
    gp = _GEOM_PROSE_RE.search(prompt)
    if gp:
        a1, r_g = int(gp.group(1)), int(gp.group(2))
        n_terms = int(gp.group(3) or gp.group(4))
        if not (1 <= n_terms <= 100):
            return True, None
        if r_g == 0:
            expr = f"{a1}"
        elif r_g == 1:
            if abs(a1) * n_terms >= _FLOAT64_EXACT_INT_LIMIT:
                return True, None
            expr = f"({a1})*({n_terms})"
        else:
            if max(abs(a1), 1) * (abs(r_g) ** (n_terms + 1)) >= _FLOAT64_EXACT_INT_LIMIT:
                return True, None
            expr = f"({a1})*((({r_g})**{n_terms})-1)/(({r_g})-1)"
        return True, V3VerificationSpec(
            rule_id="v3a_geom_series_prose_exact",
            call=vs.ToolCall("arithmetic", {"expression": expr}),
            evaluate=_exact_int_evaluator(cand_int, is_non_int),
            scope=v2_runner.VERIFIER_SCOPE_FINAL,
            origin="v3a_patched",
        )

    return False, None


def extract_blind_verification_spec_v3(
    blind_item: Mapping[str, Any],
    candidate: v2_runner.CandidateTrace,
) -> tuple[bool, Optional[V3VerificationSpec]]:
    """Construct a V3-A deterministic blind verification spec strictly from prompt + candidate.

    Returns ``(v3_claimed, spec)``:
    - When ``v3_claimed=True`` and ``spec=None``, the item belongs to a V3-A family whose
      applicability/exactness guard abstained (verdict ``inconclusive``).
    - When ``v3_claimed=False`` and ``spec=None``, no V2/V3 rule covers the prompt
      (verdict ``unverifiable``, preserving exact V2 parity on unaffected families).
    """
    eval_suite.assert_inference_item_blind(blind_item)
    prompt = str(blind_item.get("prompt") or "")

    claimed_ph, ph_spec = _extract_ph_v3_spec(prompt, candidate)
    if claimed_ph:
        return True, ph_spec

    claimed_series, series_spec = _extract_series_v3_spec(prompt, candidate)
    if claimed_series:
        return True, series_spec

    # Delegate all unaffected families unchanged to frozen V2
    v2_spec = v2_runner.extract_blind_verification_spec(blind_item, candidate)
    if v2_spec is None:
        return False, None
    call, v2_check_fn, scope = v2_spec
    cand_val = v2_runner._parse_numeric_candidate(candidate.extracted_key)
    if cand_val is None:
        return False, None

    def _eval_v2(out: Any) -> str:
        return VERDICT_CONFIRMED if bool(v2_check_fn(out, cand_val)) else VERDICT_FALSIFIED

    return False, V3VerificationSpec(
        rule_id=f"v2_delegated::{call.tool}",
        call=call,
        evaluate=_eval_v2,
        scope=scope,
        origin="v2_delegated",
    )


def verify_candidates_v3(
    *,
    blind_item: Mapping[str, Any],
    candidates: Sequence[v2_runner.CandidateTrace],
    executor: vs.ToolExecutor,
) -> dict[str, Any]:
    """Verify candidates in place using V3-A 3-way verdicts via frozen bounded ``ToolExecutor``."""
    meta: dict[str, Any] = {
        "verifier_version": VERIFIER_VERSION,
        "verifier_calls": 0,
        "verifier_exec_ok": 0,
        "verifier_confirmed": 0,
        "verifier_confirmed_final": 0,
        "verifier_confirmed_partial": 0,
        "verifier_falsified": 0,
        "verifier_inconclusive": 0,
        "verifier_covered": False,
        "verifier_overhead_seconds": 0.0,
        "sandbox_cpu_seconds": 0.0,
        "tool_counts": {},
        "rule_counts": {},
    }
    for cand in candidates:
        if cand.verifier_status is not None:
            continue
        v3_claimed, spec = extract_blind_verification_spec_v3(blind_item, cand)
        if spec is None:
            cand.verifier_status = VERDICT_INCONCLUSIVE if v3_claimed else "unverifiable"
            cand.verifier_scope = None
            meta["verifier_inconclusive"] += 1
            continue
        meta["verifier_covered"] = True
        meta["verifier_calls"] += 1
        meta["tool_counts"][spec.call.tool] = meta["tool_counts"].get(spec.call.tool, 0) + 1
        meta["rule_counts"][spec.rule_id] = meta["rule_counts"].get(spec.rule_id, 0) + 1
        t0 = time.monotonic()
        res = executor.execute(spec.call)
        meta["verifier_overhead_seconds"] += round(time.monotonic() - t0, 4)
        meta["sandbox_cpu_seconds"] += float(res.sandbox_cpu_seconds)
        if not res.ok:
            cand.verifier_status = "error"
            cand.verifier_scope = None
            cand.verifier_details = {"tool": spec.call.tool, "rule_id": spec.rule_id, "error_class": res.error_class, "error": res.error_message}
            continue
        meta["verifier_exec_ok"] += 1
        try:
            verdict = spec.evaluate(res.output)
        except Exception as exc:  # noqa: BLE001
            cand.verifier_status = "error"
            cand.verifier_scope = None
            cand.verifier_details = {"rule_id": spec.rule_id, "error_class": "check_error", "error": str(exc)[:200]}
            continue
        if verdict == VERDICT_CONFIRMED:
            cand.verifier_status = VERDICT_CONFIRMED
            cand.verifier_scope = spec.scope
            meta["verifier_confirmed"] += 1
            if spec.scope == v2_runner.VERIFIER_SCOPE_FINAL:
                meta["verifier_confirmed_final"] += 1
            else:
                meta["verifier_confirmed_partial"] += 1
        elif verdict == VERDICT_FALSIFIED:
            cand.verifier_status = VERDICT_FALSIFIED
            cand.verifier_scope = spec.scope
            meta["verifier_falsified"] += 1
        else:
            cand.verifier_status = VERDICT_INCONCLUSIVE
            cand.verifier_scope = None
            meta["verifier_inconclusive"] += 1
        cand.verifier_details = {
            "rule_id": spec.rule_id,
            "origin": spec.origin,
            "tool": spec.call.tool,
            "scope": cand.verifier_scope,
            "verdict": cand.verifier_status,
            "output": res.output,
        }
    return meta


def replay_balanced_verified_on_pool(
    *,
    blind_item: Mapping[str, Any],
    candidate_pool: Sequence[Mapping[str, Any]],
    policy: v2_runner.ControllerPolicy,
    executor: vs.ToolExecutor,
    verifier_version: str = VERIFIER_VERSION,
) -> dict[str, Any]:
    """Replay exact frozen ``balanced_verified`` routing & selection on an identical blind candidate pool.

    Supports both ``verifier_version="v2"`` (frozen ``edgethink_live_runner``) and ``"v3a"``
    (``verify_candidates_v3``) on byte-identical candidates so V2 vs V3 paired comparisons isolate
    strictly the deterministic verifier change with zero sampling variance.
    """
    eval_suite.assert_inference_item_blind(blind_item)
    dom = str(blind_item["domain"])
    if verifier_version not in ("v2", "v3a"):
        raise ValueError(f"Unsupported verifier_version: {verifier_version!r}")

    def _to_trace(raw: Mapping[str, Any]) -> v2_runner.CandidateTrace:
        return v2_runner.CandidateTrace(
            attempt_idx=int(raw["attempt_idx"]),
            seed=int(raw["seed"]),
            text=str(raw["text"]),
            completion_tokens=int(raw["completion_tokens"]),
            prompt_tokens_initial=int(raw.get("prompt_tokens_initial", raw.get("prompt_tokens", 0))),
            prompt_tokens_continuation=int(raw.get("prompt_tokens_continuation", 0)),
            finish_reason=str(raw.get("finish_reason", "stop")),
            truncated=bool(raw.get("truncated", False)),
            aborted_early=False,
            discarded_tokens=0,
            two_stage_continued=False,
            mean_logprob=raw.get("mean_logprob"),
            wall_seconds=float(raw.get("wall_seconds", raw.get("request_wall_seconds", 0.0))),
            gpu_seconds=float(raw.get("gpu_seconds", raw.get("request_wall_seconds", 0.0))),
            extracted_key=raw.get("extracted_key"),
            valid_format=bool(raw.get("valid_format", False)),
        )

    def _verify(cands: Sequence[v2_runner.CandidateTrace]) -> dict[str, Any]:
        if verifier_version == "v2":
            return v2_runner._verify_candidates_with_dispatcher(
                blind_item=blind_item, candidates=cands, executor=executor
            )
        return verify_candidates_v3(blind_item=blind_item, candidates=cands, executor=executor)

    if not candidate_pool:
        raise ValueError(f"Empty candidate_pool for item {blind_item.get('id')!r}")

    pool = [_to_trace(c) for c in candidate_pool]
    used: list[v2_runner.CandidateTrace] = [pool[0]]
    agg_meta: dict[str, Any] = {
        "verifier_version": verifier_version,
        "verifier_calls": 0,
        "verifier_exec_ok": 0,
        "verifier_confirmed": 0,
        "verifier_confirmed_final": 0,
        "verifier_confirmed_partial": 0,
        "verifier_falsified": 0,
        "verifier_inconclusive": 0,
        "verifier_covered": False,
        "verifier_overhead_seconds": 0.0,
        "sandbox_cpu_seconds": 0.0,
        "tool_counts": {},
    }

    def _merge(m: Mapping[str, Any]) -> None:
        agg_meta["verifier_calls"] += int(m.get("verifier_calls", 0))
        agg_meta["verifier_exec_ok"] += int(m.get("verifier_exec_ok", 0))
        agg_meta["verifier_confirmed"] += int(m.get("verifier_confirmed", 0))
        agg_meta["verifier_confirmed_final"] += int(m.get("verifier_confirmed_final", 0))
        agg_meta["verifier_confirmed_partial"] += int(m.get("verifier_confirmed_partial", 0))
        agg_meta["verifier_falsified"] += int(m.get("verifier_falsified", 0))
        agg_meta["verifier_inconclusive"] += int(m.get("verifier_inconclusive", 0))
        agg_meta["verifier_covered"] = bool(agg_meta["verifier_covered"] or m.get("verifier_covered"))
        agg_meta["verifier_overhead_seconds"] = round(
            float(agg_meta["verifier_overhead_seconds"]) + float(m.get("verifier_overhead_seconds", 0.0)), 4
        )
        agg_meta["sandbox_cpu_seconds"] = round(
            float(agg_meta["sandbox_cpu_seconds"]) + float(m.get("sandbox_cpu_seconds", 0.0)), 4
        )
        for tk, tv in (m.get("tool_counts") or {}).items():
            agg_meta["tool_counts"][tk] = agg_meta["tool_counts"].get(tk, 0) + int(tv)

    # Identical frozen B1-R v2 balanced_verified routing rules (edgethink_live_runner.py:1807-1848)
    long_thresh = int(policy.checkpoint_p * 1.15)
    c0 = used[0]
    _merge(_verify([c0]))

    c0_final_ok = c0.verifier_status == VERDICT_CONFIRMED and c0.verifier_scope == v2_runner.VERIFIER_SCOPE_FINAL
    c0_falsified = c0.verifier_status == VERDICT_FALSIFIED
    need_k2 = c0.truncated or (not c0.valid_format) or c0_falsified
    if policy.escalate_to_k2_on_long_or_unboxed and c0.completion_tokens >= long_thresh and not c0_final_ok:
        need_k2 = True

    if need_k2 and len(pool) >= 2:
        c1 = pool[1]
        used.append(c1)
        _merge(_verify([c1]))
        c1_final_ok = c1.verifier_status == VERDICT_CONFIRMED and c1.verifier_scope == v2_runner.VERIFIER_SCOPE_FINAL
        disagree = (not c0.valid_format) or (not c1.valid_format) or (c0.extracted_key != c1.extracted_key)
        need_k3 = (
            (not c1_final_ok)
            and (
                (policy.escalate_to_k3_on_disagreement and disagree)
                or c0_falsified
                or c1.verifier_status == VERDICT_FALSIFIED
            )
        )
        if need_k3 and len(pool) >= 3:
            c2 = pool[2]
            used.append(c2)
            _merge(_verify([c2]))

    chosen, sel_meta = v2_runner.select_candidate(used, domain=dom, strategy=policy.selector)
    uniq_gen = sum(c.completion_tokens for c in used)
    uniq_pre = sum(c.prompt_tokens_initial + c.prompt_tokens_continuation for c in used)
    return {
        "id": str(blind_item["id"]),
        "domain": dom,
        "family": str(blind_item.get("family") or "unknown"),
        "family_group": str(blind_item.get("family_group") or "unknown"),
        "verifier_version": verifier_version,
        "mode": f"balanced_verified_{verifier_version}",
        "chosen_text": chosen.text,
        "chosen_key": chosen.extracted_key,
        "chosen_attempt_idx": chosen.attempt_idx,
        "chosen_verifier_status": chosen.verifier_status,
        "chosen_verifier_scope": chosen.verifier_scope,
        "num_candidates_used": len(used),
        "stopped_at_k1": len(used) == 1,
        "unique_generated_tokens": uniq_gen,
        "unique_prefill_tokens": uniq_pre,
        "selection_meta": sel_meta,
        "verifier_meta": agg_meta,
        "candidates_used": [dataclasses.asdict(c) for c in used],
    }
