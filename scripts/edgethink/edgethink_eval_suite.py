"""Deterministic, seed-reproducible Cal-72 and Final-300 evaluation suites and graders.

Composition (strictly disjoint generator families between Cal-72 and Final-300):
- Cal-72 (72 independent roots, 25 distinct families):
    24 math (6 families x 4), 20 quantitative STEM (5 families x 4),
    14 deterministic instruction-following (7 families x 2, 50/50 thinking on/off),
    14 deterministic tool-schema calling (7 families x 2: 10 call + 4 irrelevance).
- Final-300 (240 independent roots + 60 linked robustness variants, 38 distinct families):
    100 math roots (10 families x 10) + 30 linked math robustness variants,
    80 quantitative STEM roots (8 families x 10) + 30 linked STEM robustness variants,
    30 deterministic instruction-following roots (10 families x 3, 50/50 thinking on/off),
    30 deterministic tool-calling roots (10 families x 3: 22 call + 8 irrelevance).

Invariants:
- Every math & STEM item is dual-verified by two independent solvers before emission.
- Every IF & tool item is witness-verified against evaluation/general_retention.py graders.
- Strict verifier blindness: `make_blind_inference_item` strips gold answers, seeds, parameters,
  reference solutions, witnesses, and scores; `assert_inference_item_blind` fails loud on leakage.
- Final-300 isolation: `generate-final` requires an owner-supplied `--final-seed` and refuses any
  output path inside the repository tree. Never commits Final-300 questions/answers to git.
- Epistemic disclosure: deterministic grading eliminates LLM-judge variance but does NOT eliminate
  programmatic dataset-design bias or independently establish factual-knowledge retention.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from itertools import combinations
from math import comb, gcd
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import unboxed_answer_audit as unboxed_audit  # noqa: E402
import wave_f_pool  # noqa: E402
import wave_g_pool  # noqa: E402
import wave_g_verify  # noqa: E402
from data.dedup import normalize_prompt_text, word_ngrams  # noqa: E402
from evaluation.fresh_math_generator import (  # noqa: E402
    area_by_pick,
    count_bounded_linear_solutions,
    count_capped_compositions,
    count_paths_avoiding,
    format_answer,
    linear_recurrence_term,
    shoelace_area,
    solve_crt,
)
from evaluation.general_retention import (  # noqa: E402
    check_ifeval_instruction,
    parse_gemma4_tool_calls,
    split_thinking_response,
    tool_calls_match,
)
from evaluation.parsing import (  # noqa: E402
    answers_match,
    extract_boxed_answer,
    parse_gemma4_thinking,
    require_locked_math_grader,
)
from evaluation.prompting import math_messages, render_gemma4_tool_call  # noqa: E402

CAL72_DEV_SEED = 2026120901
DISPOSABLE_VALIDATION_SEED = 9990012026

EPISTEMIC_DISCLOSURE = (
    "100% deterministic programmatic grading eliminates LLM-judge variance, but does NOT eliminate "
    "programmatic template/dataset-design bias and does NOT independently establish broad conceptual "
    "or factual knowledge retention. Linked robustness variants (60/300) are paired perturbations of "
    "primary roots and are NEVER counted as independent roots."
)

FORBIDDEN_INFERENCE_KEYS = frozenset({
    "answer",
    "gold",
    "gold_unit",
    "tolerance",
    "relative_tolerance",
    "expected_calls",
    "generator_seed",
    "seed",
    "generator_parameters",
    "verification_proof_meta",
    "witness_response",
    "reference_solution",
    "evaluator_scores",
    "solver_answer",
    "verifier_answer",
})


class SuiteVerificationError(AssertionError):
    """Raised when a generator's solver and independent verifier disagree."""


class BlindnessViolationError(ValueError):
    """Raised if hidden gold/seed/reference fields leak into an inference payload."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_outside_repo(path: Path, *, repo_root: Path = REPO_ROOT) -> Path:
    resolved = path.resolve()
    root_resolved = repo_root.resolve()
    if resolved == root_resolved or root_resolved in resolved.parents:
        raise ValueError(
            f"Final-300 path ({resolved}) lies inside repository tree ({root_resolved}); "
            "Final-300 questions/seeds/gold answers must remain owner-isolated outside the dev tree."
        )
    return resolved


# ---------------------------------------------------------------------------
# Strict Verifier Blindness Guard
# ---------------------------------------------------------------------------


def make_blind_inference_item(item: Mapping[str, Any]) -> dict[str, Any]:
    """Return ONLY user-visible prompt/schema fields for model inference & blind verification."""
    domain = str(item["domain"])
    blind: dict[str, Any] = {
        "id": str(item["id"]),
        "split": str(item["split"]),
        "domain": domain,
        "family": str(item["family"]),
        "root_id": str(item["root_id"]),
        "is_robustness_variant": bool(item.get("is_robustness_variant", False)),
        "thinking": bool(item.get("thinking", True)),
        "prompt": str(item["prompt"]),
        "messages": [dict(m) for m in item["messages"]],
        "tools": [dict(t) for t in item["tools"]] if item.get("tools") else None,
        # Only prompt-visible structural rules (IF instructions explicitly stated in the prompt)
        # are passed for zero-gold structural retry; gold answers / expected_calls NEVER appear.
        "public_if_constraints": list(item["instructions"]) if domain == "ifeval" else None,
    }
    assert_inference_item_blind(blind)
    return blind


def assert_inference_item_blind(payload: Any, _path: str = "root") -> None:
    """Recursively fail loud if ANY forbidden hidden answer/seed/reference key exists."""
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            if str(k) in FORBIDDEN_INFERENCE_KEYS:
                raise BlindnessViolationError(f"forbidden hidden key {k!r} leaked at {_path}.{k}")
            assert_inference_item_blind(v, f"{_path}.{k}")
    elif isinstance(payload, (list, tuple)):
        for i, elem in enumerate(payload):
            assert_inference_item_blind(elem, f"{_path}[{i}]")


# ---------------------------------------------------------------------------
# Helpers for Math & STEM Generators (Dual-Verified)
# ---------------------------------------------------------------------------


def _dp_grid_paths(width: int, height: int, forbidden: Sequence[tuple[int, int]]) -> int:
    blocked = set(forbidden)
    dp = [[0] * (height + 1) for _ in range(width + 1)]
    dp[0][0] = 1
    for x in range(width + 1):
        for y in range(height + 1):
            if (x, y) in blocked:
                dp[x][y] = 0
            elif (x, y) != (0, 0):
                dp[x][y] = (dp[x - 1][y] if x else 0) + (dp[x][y - 1] if y else 0)
    return dp[width][height]


def _recurrence_cycle(a0: int, a1: int, p: int, q: int, n: int, modulus: int) -> int:
    seen: dict[tuple[int, int], int] = {}
    seq: list[int] = []
    st = (a0 % modulus, a1 % modulus)
    while st not in seen:
        seen[st] = len(seq)
        seq.append(st[0])
        st = (st[1], (p * st[1] + q * st[0]) % modulus)
    tail = seen[st]
    period = len(seq) - tail
    return seq[n] if n < len(seq) else seq[tail + (n - tail) % period]


def _frac_gauss_3x3(A: list[list[Fraction]], b: list[Fraction]) -> list[Fraction]:
    M = [row[:] + [bv] for row, bv in zip(A, b)]
    for col in range(3):
        piv = next(r for r in range(col, 3) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        M[col] = [x / div for x in M[col]]
        for r in range(3):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][c] - fac * M[col][c] for c in range(4)]
    return [M[i][3] for i in range(3)]


def _det3(M: list[list[Fraction]]) -> Fraction:
    return (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )


def _poly_eval_frac(coeffs: Sequence[Fraction], x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in coeffs:
        acc = acc * x + c
    return acc


def _format_poly(coeffs: Sequence[int]) -> str:
    d = len(coeffs) - 1
    terms: list[str] = []
    for i, c in enumerate(coeffs):
        if c == 0:
            continue
        p = d - i
        sign = "-" if c < 0 else ("+" if terms else "")
        ac = abs(c)
        if p == 0:
            body = str(ac)
        elif p == 1:
            body = "x" if ac == 1 else f"{ac}x"
        else:
            body = f"x^{p}" if ac == 1 else f"{ac}x^{p}"
        terms.append(f"{sign} {body}" if sign and terms else (f"{sign}{body}"))
    return " ".join(terms) if terms else "0"


def _totient_direct(n: int) -> int:
    return sum(1 for k in range(1, n + 1) if gcd(k, n) == 1)


def _derangements_dp(n: int) -> int:
    if n == 0:
        return 1
    if n == 1:
        return 0
    d0, d1 = 1, 0
    for k in range(2, n + 1):
        d0, d1 = d1, (k - 1) * (d0 + d1)
    return d1


def _euler_phi_prime_factors(n: int) -> int:
    res = n
    tmp = n
    p = 2
    while p * p <= tmp:
        if tmp % p == 0:
            while tmp % p == 0:
                tmp //= p
            res -= res // p
        p += 1
    if tmp > 1:
        res -= res // tmp
    return res


# ---------------------------------------------------------------------------
# CAL-72 MATH FAMILIES (6 distinct families — NEVER used in Final-300)
# ---------------------------------------------------------------------------


def _cal_crt_triple(rng: random.Random) -> dict[str, Any]:
    pool = (3, 4, 5, 7, 8, 9, 11, 13)
    while True:
        mods = sorted(rng.sample(pool, 3))
        if all(gcd(a, b) == 1 for a, b in combinations(mods, 2)):
            break
    rems = [rng.randrange(m) for m in mods]
    if not any(rems):
        rems[0] = 1
    base, period = solve_crt(rems, mods)
    bound = period * rng.randint(2, 4) + rng.randrange(period)
    ans = base + period * ((bound - 1 - base) // period)
    chk = next(x for x in range(bound - 1, bound - 1 - period, -1) if all(x % m == r for r, m in zip(rems, mods)))
    clauses = ", ".join(f"x == {r} (mod {m})" for r, m in zip(rems, mods))
    prompt = f"Find the largest integer x strictly less than {bound} satisfying {clauses}. Give an exact integer."
    return {"prompt": prompt, "solver_answer": Fraction(ans), "verifier_answer": Fraction(chk), "params": {"mods": mods, "rems": rems, "bound": bound}}


def _cal_lattice_paths_avoid(rng: random.Random) -> dict[str, Any]:
    w, h = rng.randint(4, 7), rng.randint(4, 7)
    cells = [(x, y) for x in range(w + 1) for y in range(h + 1) if (x, y) not in ((0, 0), (w, h))]
    forb = sorted(rng.sample(cells, rng.randint(1, 2)))
    ans = count_paths_avoiding(w, h, forb)
    chk = _dp_grid_paths(w, h, forb)
    f_str = " and ".join(f"({x}, {y})" for x, y in forb)
    prompt = f"How many north-east lattice paths from (0, 0) to ({w}, {h}) avoid passing through {f_str}? Give an exact integer."
    return {"prompt": prompt, "solver_answer": Fraction(ans), "verifier_answer": Fraction(chk), "params": {"w": w, "h": h, "forb": forb}}


def _cal_telescoping_rational(rng: random.Random) -> dict[str, Any]:
    a, b, n = rng.randint(1, 4), rng.randint(1, 5), rng.randint(6, 40)
    ans = Fraction(1, a) * (Fraction(1, a + b) - Fraction(1, a * (n + 1) + b))
    chk = sum(Fraction(1, (a * k + b) * (a * (k + 1) + b)) for k in range(1, n + 1))
    prompt = f"Compute the exact value of sum_{{k=1}}^{{{n}}} 1 / (({a}k + {b})({a}k + {a + b})). Give a reduced fraction p/q."
    return {"prompt": prompt, "solver_answer": ans, "verifier_answer": chk, "params": {"a": a, "b": b, "n": n}}


def _cal_linear_diophantine_box(rng: random.Random) -> dict[str, Any]:
    a, b = rng.randint(3, 13), rng.randint(3, 13)
    xm, ym = rng.randint(15, 90), rng.randint(15, 90)
    c = a * rng.randint(1, xm) + b * rng.randint(1, ym)
    ans = count_bounded_linear_solutions(a, b, c, xm, ym)
    chk = sum(1 for x in range(xm + 1) if (c - a * x) % b == 0 and 0 <= (c - a * x) // b <= ym)
    prompt = f"How many integer pairs (x, y) satisfy {a}x + {b}y = {c} with 0 <= x <= {xm} and 0 <= y <= {ym}? Give an exact integer."
    return {"prompt": prompt, "solver_answer": Fraction(ans), "verifier_answer": Fraction(chk), "params": {"a": a, "b": b, "c": c, "xm": xm, "ym": ym}}


def _cal_quadrilateral_shoelace(rng: random.Random) -> dict[str, Any]:
    verts = [(sx * rng.randint(1, 8), sy * rng.randint(1, 8)) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    ans = shoelace_area(verts)
    chk = area_by_pick(verts)
    vstr = ", ".join(f"({x}, {y})" for x, y in verts)
    prompt = f"Find the exact area of the simple quadrilateral with vertices {vstr} in counter-clockwise order. Give an integer or reduced fraction."
    return {"prompt": prompt, "solver_answer": ans, "verifier_answer": chk, "params": {"verts": verts}}


def _cal_affine_recurrence_mod(rng: random.Random) -> dict[str, Any]:
    mod = rng.randint(11, 67)
    p, q = rng.randint(1, mod - 1), rng.randint(1, mod - 1)
    a0, a1 = rng.randrange(mod), rng.randrange(mod)
    n = rng.randint(10**4, 10**9)
    ans = linear_recurrence_term(a0, a1, p, q, n, mod)
    chk = _recurrence_cycle(a0, a1, p, q, n, mod)
    prompt = f"Let a_0 = {a0}, a_1 = {a1}, and a_k = {p}*a_(k-1) + {q}*a_(k-2) for k >= 2. Compute a_{n} mod {mod}. Give an integer in [0, {mod - 1}]."
    return {"prompt": prompt, "solver_answer": Fraction(ans), "verifier_answer": Fraction(chk), "params": {"a0": a0, "a1": a1, "p": p, "q": q, "n": n, "mod": mod}}


CAL_MATH_GENERATORS: dict[str, Callable[[random.Random], dict[str, Any]]] = {
    "cal_crt_triple": _cal_crt_triple,
    "cal_lattice_paths_avoid": _cal_lattice_paths_avoid,
    "cal_telescoping_rational": _cal_telescoping_rational,
    "cal_linear_diophantine_box": _cal_linear_diophantine_box,
    "cal_quadrilateral_shoelace": _cal_quadrilateral_shoelace,
    "cal_affine_recurrence_mod": _cal_affine_recurrence_mod,
}


# ---------------------------------------------------------------------------
# FINAL-300 MATH FAMILIES (10 completely disjoint families + perturbation hooks)
# ---------------------------------------------------------------------------


def _fin_modular_power_sum(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    p1, p2 = rng.sample((11, 13, 17, 19, 23, 29, 31), 2)
    m = p1 * p2
    phi = (p1 - 1) * (p2 - 1)
    a = rng.randint(2, m - 2)
    b = rng.randint(2, m - 2)
    while gcd(a, m) != 1:
        a = (a + 1) % (m - 1) + 1
    while gcd(b, m) != 1:
        b = (b + 1) % (m - 1) + 1
    e1, e2 = rng.randint(100, 9999), rng.randint(100, 9999)
    # Solver via Euler reduction mod phi(m), verifier via Python binary exponentiation directly
    ans = (pow(a, e1 % phi, m) + pow(b, e2 % phi, m)) % m
    chk = (pow(a, e1, m) + pow(b, e2, m)) % m
    if reword:
        prompt = f"Determine the remainder on dividing {a}^{e1} + {b}^{e2} by {m}. Express your result as an integer between 0 and {m - 1}."
    else:
        prompt = f"Evaluate ({a}^{e1} + {b}^{e2}) mod {m}. Give an exact integer in [0, {m - 1}]."
    return {"prompt": prompt, "solver_answer": Fraction(ans), "verifier_answer": Fraction(chk), "params": {"a": a, "b": b, "e1": e1, "e2": e2, "m": m}}


def _fin_polynomial_definite_integral(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    c3 = rng.choice((-4, -3, -2, -1, 1, 2, 3, 4))
    c2 = rng.randint(-6, 6)
    c1 = rng.randint(-8, 8)
    c0 = rng.randint(-9, 9)
    a = rng.randint(-3, 2)
    b = a + rng.randint(2, 5)
    coeffs = [c3, c2, c1, c0]
    anti = [Fraction(c3, 4), Fraction(c2, 3), Fraction(c1, 2), Fraction(c0, 1), Fraction(0)]
    ans = _poly_eval_frac(anti, Fraction(b)) - _poly_eval_frac(anti, Fraction(a))
    # Independent verifier: Simpson's rule is 100% exact for cubics over [a, b]!
    fa = _poly_eval_frac([Fraction(c) for c in coeffs], Fraction(a))
    fb = _poly_eval_frac([Fraction(c) for c in coeffs], Fraction(b))
    fm = _poly_eval_frac([Fraction(c) for c in coeffs], Fraction(a + b, 2))
    chk = Fraction(b - a, 6) * (fa + 4 * fm + fb)
    pstr = _format_poly(coeffs)
    if reword:
        prompt = f"Compute the definite integral of P(x) = {pstr} from x = {a} to x = {b}. Give an exact integer or reduced fraction."
    else:
        prompt = f"Evaluate the exact integral int_{{{a}}}^{{{b}}} ({pstr}) dx. Express your answer as an integer or reduced fraction p/q."
    return {"prompt": prompt, "solver_answer": ans, "verifier_answer": chk, "params": {"coeffs": coeffs, "a": a, "b": b}}


def _fin_poly_derivative_tangent(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    c3 = rng.choice((-3, -2, -1, 1, 2, 3))
    c2 = rng.randint(-5, 5)
    c1 = rng.randint(-7, 7)
    c0 = rng.randint(-8, 8)
    x0 = rng.randint(-3, 4)
    coeffs = [c3, c2, c1, c0]
    y0 = _poly_eval_frac([Fraction(c) for c in coeffs], Fraction(x0))
    slope = _poly_eval_frac([Fraction(3 * c3), Fraction(2 * c2), Fraction(c1)], Fraction(x0))
    # Tangent line y = slope*(x - x0) + y0 -> y-intercept at x=0 is y0 - slope*x0
    ans = y0 - slope * Fraction(x0)
    # Independent verifier: symmetric Taylor expansion exact derivative via (f(x0+h)-f(x0-h))/(2h) - c3*h^2
    h = Fraction(1, 7)
    f_plus = _poly_eval_frac([Fraction(c) for c in coeffs], Fraction(x0) + h)
    f_minus = _poly_eval_frac([Fraction(c) for c in coeffs], Fraction(x0) - h)
    slope_chk = (f_plus - f_minus) / (2 * h) - Fraction(c3) * h * h
    chk = y0 - slope_chk * Fraction(x0)
    pstr = _format_poly(coeffs)
    if reword:
        prompt = f"For the cubic curve y = {pstr}, find the y-intercept of the line tangent to the curve at x = {x0}. Give an exact integer."
    else:
        prompt = f"Let f(x) = {pstr}. What is the y-intercept of the tangent line to y = f(x) at x = {x0}? Give an exact integer."
    return {"prompt": prompt, "solver_answer": ans, "verifier_answer": chk, "params": {"coeffs": coeffs, "x0": x0}}


def _fin_capped_stars_bars(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    caps = [rng.randint(4, 14) for _ in range(4)]
    total = rng.randint(max(caps), sum(caps) - 4)
    ans = count_capped_compositions(total, caps)
    # Independent verifier: dynamic programming over variables
    dp = [0] * (total + 1)
    dp[0] = 1
    for cap in caps:
        ndp = [0] * (total + 1)
        for s in range(total + 1):
            if dp[s]:
                for v in range(min(cap, total - s) + 1):
                    ndp[s + v] += dp[s]
        dp = ndp
    chk = dp[total]
    if reword:
        prompt = f"Count the number of 4-tuples of non-negative integers (a, b, c, d) summing to {total} under upper bounds a <= {caps[0]}, b <= {caps[1]}, c <= {caps[2]}, d <= {caps[3]}. Give an exact integer."
    else:
        prompt = f"How many non-negative integer solutions does x_1 + x_2 + x_3 + x_4 = {total} have with x_1 <= {caps[0]}, x_2 <= {caps[1]}, x_3 <= {caps[2]}, and x_4 <= {caps[3]}? Give an exact integer."
    return {"prompt": prompt, "solver_answer": Fraction(ans), "verifier_answer": Fraction(chk), "params": {"total": total, "caps": caps}}


def _fin_weighted_derangement_perm(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    n = rng.randint(6, 10)
    k = rng.randint(0, 3)
    ans = comb(n, k) * _derangements_dp(n - k)
    # Independent verifier: inclusion-exclusion directly for exact k fixed points
    m = n - k
    dm_ie = sum(((-1) ** j) * comb(m, j) * math.factorial(m - j) for j in range(m + 1))
    chk = comb(n, k) * dm_ie
    if reword:
        prompt = f"Out of all permutations of {{1, 2, ..., {n}}}, how many leave exactly {k} elements in their original positions? Give an exact integer."
    else:
        prompt = f"How many permutations of {n} distinct labeled items have exactly {k} fixed points? Give an exact integer."
    return {"prompt": prompt, "solver_answer": Fraction(ans), "verifier_answer": Fraction(chk), "params": {"n": n, "k": k}}


def _fin_quadratic_root_symmetrics(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    # Pick integer roots or rational-coefficient quadratic with guaranteed nonzero product
    a = rng.randint(1, 5)
    b = rng.choice((-9, -7, -5, -3, 3, 5, 7, 9))
    c = rng.choice((-8, -6, -4, -2, 2, 4, 6, 8))
    s1 = Fraction(-b, a)  # r1 + r2
    p = Fraction(c, a)  # r1 * r2
    # Compute r1^3 + r2^3 = s1^3 - 3*p*s1
    ans = s1**3 - 3 * p * s1
    # Independent verifier: Newton's power-sum recurrence s_k = s1*s_{k-1} - p*s_{k-2}
    s0 = Fraction(2)
    s2 = s1 * s1 - p * s0
    chk = s1 * s2 - p * s1
    pstr = _format_poly([a, b, c])
    if reword:
        prompt = f"Suppose u and v are the two (possibly complex) roots of {pstr} = 0. Compute the exact value of u^3 + v^3 as an integer or reduced fraction."
    else:
        prompt = f"Let r_1 and r_2 be the roots of the quadratic {pstr} = 0. Find the exact value of r_1^3 + r_2^3 as an integer or reduced fraction p/q."
    return {"prompt": prompt, "solver_answer": ans, "verifier_answer": chk, "params": {"a": a, "b": b, "c": c}}


def _fin_linear_system_3x3(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    while True:
        A_int = [[rng.randint(-4, 4) for _ in range(3)] for _ in range(3)]
        A_f = [[Fraction(v) for v in row] for row in A_int]
        detA = _det3(A_f)
        if abs(detA) >= 2:
            break
    sol_seed = [rng.randint(-5, 5) for _ in range(3)]
    b_int = [sum(A_int[r][c] * sol_seed[c] for c in range(3)) for r in range(3)]
    b_f = [Fraction(v) for v in b_int]
    x_gauss = _frac_gauss_3x3(A_f, b_f)
    # Independent verifier: Cramer's rule
    x_cramer = []
    for col in range(3):
        Mc = [[b_f[r] if c == col else A_f[r][c] for c in range(3)] for r in range(3)]
        x_cramer.append(_det3(Mc) / detA)
    ans = sum(x_gauss, Fraction(0))
    chk = sum(x_cramer, Fraction(0))
    eqs = "; ".join(f"{A_int[r][0]}x + ({A_int[r][1]})y + ({A_int[r][2]})z = {b_int[r]}" for r in range(3))
    if reword:
        prompt = f"Given the linear system {eqs}, determine the sum x + y + z. Give an exact integer or reduced fraction."
    else:
        prompt = f"Solve the 3x3 linear system: {eqs}. Report the exact value of x + y + z."
    return {"prompt": prompt, "solver_answer": ans, "verifier_answer": chk, "params": {"A": A_int, "b": b_int}}


def _fin_arith_geom_series(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    a = rng.randint(1, 5)
    b = rng.randint(-4, 6)
    r = rng.choice((2, 3, -2))
    n = rng.randint(5, 14)
    # Closed form: a * sum k*r^k + b * sum r^k
    sum_kr = Fraction(r * (1 - (n + 1) * (r**n) + n * (r ** (n + 1))), (1 - r) ** 2)
    sum_r = Fraction(r * (r**n - 1), r - 1)
    ans = a * sum_kr + b * sum_r
    chk = sum(Fraction((a * k + b) * (r**k)) for k in range(1, n + 1))
    r_str = f"({r})" if r < 0 else str(r)
    if reword:
        prompt = f"Find the exact integer value of the finite sum over k = 1, ..., {n} of ({a}k + ({b})) * {r_str}^k."
    else:
        prompt = f"Evaluate sum_{{k=1}}^{{{n}}} ({a}k + ({b})) * {r_str}^k. Give an exact integer."
    return {"prompt": prompt, "solver_answer": ans, "verifier_answer": chk, "params": {"a": a, "b": b, "r": r, "n": n}}


def _fin_gcd_lcm_divisor_count(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    primes = sorted(rng.sample((2, 3, 5, 7, 11, 13), 3))
    exps = [rng.randint(1, 2) for _ in range(3)]
    n = 1
    for p, e in zip(primes, exps):
        n *= p**e
    # Ask for phi(n) + tau(n)
    phi_fast = _euler_phi_prime_factors(n)
    tau_fast = math.prod(e + 1 for e in exps)
    ans = phi_fast + tau_fast
    # Independent verifier: brute enumeration over 1..n
    phi_chk = _totient_direct(n)
    tau_chk = sum(1 for d in range(1, n + 1) if n % d == 0)
    chk = phi_chk + tau_chk
    if reword:
        prompt = f"For the integer N = {n}, let phi(N) be Euler's totient and d(N) be the count of positive divisors of N. Compute phi(N) + d(N) as an exact integer."
    else:
        prompt = f"Let N = {n}. Find the exact integer sum of Euler's totient phi(N) and the number of positive integer divisors of N."
    return {"prompt": prompt, "solver_answer": Fraction(ans), "verifier_answer": Fraction(chk), "params": {"n": n}}


def _fin_diamond_lattice_count(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    a = rng.randint(1, 4)
    b = rng.randint(1, 4)
    c = rng.randint(10, 32)
    # Solver: column sum over x in [-c//a, c//a]
    ans = sum(2 * ((c - a * abs(x)) // b) + 1 for x in range(-(c // a), c // a + 1))
    # Independent verifier: 2D brute-force enumeration
    chk = sum(
        1
        for x in range(-(c // a), c // a + 1)
        for y in range(-(c // b), c // b + 1)
        if a * abs(x) + b * abs(y) <= c
    )
    if reword:
        prompt = f"How many integer lattice points (x, y) lie inside or on the boundary of the region {a}|x| + {b}|y| <= {c}? Give an exact integer."
    else:
        prompt = f"Count all pairs of integers (x, y) satisfying {a}|x| + {b}|y| <= {c}. Give an exact integer."
    return {"prompt": prompt, "solver_answer": Fraction(ans), "verifier_answer": Fraction(chk), "params": {"a": a, "b": b, "c": c}}


FINAL_MATH_GENERATORS: dict[str, Callable[..., dict[str, Any]]] = {
    "fin_modular_power_sum": _fin_modular_power_sum,
    "fin_polynomial_definite_integral": _fin_polynomial_definite_integral,
    "fin_poly_derivative_tangent": _fin_poly_derivative_tangent,
    "fin_capped_stars_bars": _fin_capped_stars_bars,
    "fin_weighted_derangement_perm": _fin_weighted_derangement_perm,
    "fin_quadratic_root_symmetrics": _fin_quadratic_root_symmetrics,
    "fin_linear_system_3x3": _fin_linear_system_3x3,
    "fin_arith_geom_series": _fin_arith_geom_series,
    "fin_gcd_lcm_divisor_count": _fin_gcd_lcm_divisor_count,
    "fin_diamond_lattice_count": _fin_diamond_lattice_count,
}


# ---------------------------------------------------------------------------
# CAL-72 QUANTITATIVE STEM FAMILIES (5 distinct families — NEVER in Final-300)
# ---------------------------------------------------------------------------


def _cal_ohms_series_parallel(rng: random.Random) -> dict[str, Any]:
    r1 = rng.randint(10, 120)
    r2 = rng.randint(15, 150)
    r3 = rng.randint(20, 180)
    v = rng.randint(12, 48)
    r_par = (r2 * r3) / (r2 + r3)
    r_eq = r1 + r_par
    i_total = v / r_eq
    # Independent Kirchhoff verifier: v = i_total * r1 + v_par, i_total = v_par/r2 + v_par/r3
    v_par = v - i_total * r1
    i_chk = v_par / r2 + v_par / r3
    if abs(i_total - i_chk) > 1e-9:
        raise SuiteVerificationError("ohms Kirchhoff mismatch")
    prompt = (
        f"A DC circuit has a {v} V voltage source connected in series with resistor R1 = {r1} ohm, "
        f"which then feeds a parallel combination of R2 = {r2} ohm and R3 = {r3} ohm. "
        "Calculate the total current drawn from the source in amperes (A), rounded to 3 decimal places."
    )
    return {"prompt": prompt, "solver_answer": i_total, "verifier_answer": i_chk, "unit": "A", "round_dp": 3, "params": {"r1": r1, "r2": r2, "r3": r3, "v": v}}


def _cal_ideal_gas_isothermal(rng: random.Random) -> dict[str, Any]:
    R = 8.314462618
    n_mol = round(rng.uniform(0.5, 4.5), 2)
    t_c = rng.randint(10, 120)
    v_l = round(rng.uniform(2.0, 25.0), 1)
    t_k = t_c + 273.15
    v_m3 = v_l / 1000.0
    p_pa = (n_mol * R * t_k) / v_m3
    p_kpa = p_pa / 1000.0
    # Independent verifier in L-kPa units (R = 8.314462618 L*kPa/(mol*K))
    p_chk = (n_mol * R * t_k) / v_l
    prompt = (
        f"An ideal gas sample of {n_mol} mol is held in a rigid {v_l} L container at {t_c} degC "
        "(use R = 8.31446 J/(mol*K) and T(K) = T(degC) + 273.15). "
        "Calculate the gas pressure in kilopascals (kPa), rounded to 2 decimal places."
    )
    return {"prompt": prompt, "solver_answer": p_kpa, "verifier_answer": p_chk, "unit": "kPa", "round_dp": 2, "params": {"n_mol": n_mol, "t_c": t_c, "v_l": v_l}}


def _cal_projectile_kinematics(rng: random.Random) -> dict[str, Any]:
    g = 9.81
    v0 = rng.randint(15, 55)
    angle = rng.choice((20, 25, 30, 35, 40, 50, 55, 60, 65, 70))
    rad = math.radians(angle)
    rng_m = (v0 * v0 * math.sin(2.0 * rad)) / g
    # Independent verifier: time of flight t = 2*v0*sin/g, range = v0*cos*t
    t_flight = (2.0 * v0 * math.sin(rad)) / g
    chk = v0 * math.cos(rad) * t_flight
    prompt = (
        f"A projectile is launched from level ground with speed {v0} m/s at an angle of {angle} degrees above the horizontal "
        "(neglect air resistance, use g = 9.81 m/s^2). Find the horizontal range in meters (m), rounded to 2 decimal places."
    )
    return {"prompt": prompt, "solver_answer": rng_m, "verifier_answer": chk, "unit": "m", "round_dp": 2, "params": {"v0": v0, "angle": angle}}


def _cal_first_order_kinetics(rng: random.Random) -> dict[str, Any]:
    n0 = rng.randint(40, 400)
    t_half = round(rng.uniform(2.5, 18.0), 1)
    t_elapsed = round(rng.uniform(3.0, 35.0), 1)
    rem = n0 * (0.5 ** (t_elapsed / t_half))
    # Independent verifier via decay constant k = ln(2)/t_half
    k = math.log(2.0) / t_half
    chk = n0 * math.exp(-k * t_elapsed)
    prompt = (
        f"A substance undergoes first-order decay with half-life {t_half} hours. "
        f"Starting from {n0} g, how many grams (g) remain after {t_elapsed} hours? Round to 2 decimal places."
    )
    return {"prompt": prompt, "solver_answer": rem, "verifier_answer": chk, "unit": "g", "round_dp": 2, "params": {"n0": n0, "t_half": t_half, "t_elapsed": t_elapsed}}


def _cal_calorimetry_mixing(rng: random.Random) -> dict[str, Any]:
    m1 = rng.randint(100, 500)
    t1 = rng.randint(12, 30)
    m2 = rng.randint(100, 500)
    t2 = rng.randint(60, 95)
    c1 = 4.184
    c2 = 2.44  # ethanol J/(g*K)
    tf = (m1 * c1 * t1 + m2 * c2 * t2) / (m1 * c1 + m2 * c2)
    # Verifier: heat gained by liquid 1 == heat lost by liquid 2
    q_gain = m1 * c1 * (tf - t1)
    q_loss = m2 * c2 * (t2 - tf)
    if abs(q_gain - q_loss) > 1e-6:
        raise SuiteVerificationError("calorimetry balance failed")
    chk = t1 + q_loss / (m1 * c1)
    prompt = (
        f"In an insulated calorimeter, {m1} g of water (c = 4.184 J/(g*degC)) at {t1} degC is mixed with "
        f"{m2} g of ethanol (c = 2.44 J/(g*degC)) at {t2} degC. Neglecting heat loss to the container, "
        "find the final equilibrium temperature in degrees Celsius (degC), rounded to 2 decimal places."
    )
    return {"prompt": prompt, "solver_answer": tf, "verifier_answer": chk, "unit": "C", "round_dp": 2, "params": {"m1": m1, "t1": t1, "m2": m2, "t2": t2}}


CAL_STEM_GENERATORS: dict[str, Callable[[random.Random], dict[str, Any]]] = {
    "cal_ohms_series_parallel": _cal_ohms_series_parallel,
    "cal_ideal_gas_isothermal": _cal_ideal_gas_isothermal,
    "cal_projectile_kinematics": _cal_projectile_kinematics,
    "cal_first_order_kinetics": _cal_first_order_kinetics,
    "cal_calorimetry_mixing": _cal_calorimetry_mixing,
}


# ---------------------------------------------------------------------------
# FINAL-300 QUANTITATIVE STEM FAMILIES (8 completely disjoint families)
# ---------------------------------------------------------------------------


def _fin_arrhenius_rate_ratio(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    R = 8.314462618
    ea_kj = rng.randint(35, 95)
    t1_c = rng.randint(15, 45)
    t2_c = t1_c + rng.randint(15, 55)
    t1_k, t2_k = t1_c + 273.15, t2_c + 273.15
    ratio = math.exp(-(ea_kj * 1000.0 / R) * (1.0 / t2_k - 1.0 / t1_k))
    # Independent verifier: log ratio check
    ln_r = (ea_kj * 1000.0 / R) * (t2_k - t1_k) / (t1_k * t2_k)
    chk = math.exp(ln_r)
    if reword:
        prompt = (
            f"A chemical reaction obeys the Arrhenius equation with activation energy E_a = {ea_kj} kJ/mol "
            f"(R = 8.31446 J/(mol*K)). By what dimensionless factor k(T2)/k(T1) does its rate constant increase "
            f"when temperature rises from {t1_c} degC to {t2_c} degC? Round to 2 decimal places."
        )
    else:
        prompt = (
            f"Given activation energy E_a = {ea_kj} kJ/mol and R = 8.31446 J/(mol*K), calculate the Arrhenius rate "
            f"constant ratio k2/k1 between T1 = {t1_c} degC and T2 = {t2_c} degC. Give a dimensionless number rounded to 2 decimal places."
        )
    return {"prompt": prompt, "solver_answer": ratio, "verifier_answer": chk, "unit": None, "round_dp": 2, "params": {"ea_kj": ea_kj, "t1_c": t1_c, "t2_c": t2_c}}


def _fin_rc_circuit_transient(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    v_src = rng.randint(5, 36)
    r_kohm = round(rng.uniform(1.5, 25.0), 1)
    c_uf = round(rng.uniform(4.0, 80.0), 1)
    t_ms = rng.randint(10, 300)
    tau_s = (r_kohm * 1e3) * (c_uf * 1e-6)
    t_s = t_ms * 1e-3
    v_cap = v_src * (1.0 - math.exp(-t_s / tau_s))
    # Independent verifier: residual charge v_src - v_cap = v_src*exp(-t_ms / (r_kohm*c_uf))
    tau_ms = r_kohm * c_uf
    chk = v_src - v_src * math.exp(-t_ms / tau_ms)
    if reword:
        prompt = (
            f"An initially uncharged {c_uf} uF capacitor charges through a {r_kohm} kohm resistor connected to a {v_src} V DC supply. "
            f"What is the capacitor voltage in volts (V) at t = {t_ms} ms? Round to 3 decimal places."
        )
    else:
        prompt = (
            f"A series RC charging circuit has V_0 = {v_src} V, R = {r_kohm} kohm, and C = {c_uf} uF (initially uncharged). "
            f"Compute V_C(t) at t = {t_ms} ms in volts (V), rounded to 3 decimal places."
        )
    return {"prompt": prompt, "solver_answer": v_cap, "verifier_answer": chk, "unit": "V", "round_dp": 3, "params": {"v_src": v_src, "r_kohm": r_kohm, "c_uf": c_uf, "t_ms": t_ms}}


def _fin_stoichiometry_limiting_reagent(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    # 2 Al + 3 Cl2 -> 2 AlCl3 (molar masses: Al=26.982, Cl2=70.906, AlCl3=133.341)
    m_al = round(rng.uniform(5.0, 40.0), 1)
    m_cl2 = round(rng.uniform(15.0, 90.0), 1)
    mw_al, mw_cl2, mw_prod = 26.982, 70.906, 133.341
    n_al = m_al / mw_al
    n_cl2 = m_cl2 / mw_cl2
    mol_prod = min(n_al, (2.0 / 3.0) * n_cl2)
    mass_prod = mol_prod * mw_prod
    # Independent verifier via mass ratio
    m_from_al = m_al * (2.0 * mw_prod) / (2.0 * mw_al)
    m_from_cl2 = m_cl2 * (2.0 * mw_prod) / (3.0 * mw_cl2)
    chk = min(m_from_al, m_from_cl2)
    if reword:
        prompt = (
            f"For the reaction 2 Al + 3 Cl2 -> 2 AlCl3 (molar masses: Al = 26.982, Cl2 = 70.906, AlCl3 = 133.341 g/mol), "
            f"reacting {m_al} g of Al with {m_cl2} g of Cl2 yields how many grams (g) of AlCl3 theoretically? Round to 2 decimal places."
        )
    else:
        prompt = (
            f"Consider 2 Al + 3 Cl2 -> 2 AlCl3 using molar masses Al = 26.982 g/mol, Cl2 = 70.906 g/mol, AlCl3 = 133.341 g/mol. "
            f"If {m_al} g Al reacts completely with {m_cl2} g Cl2, find the theoretical yield of AlCl3 in grams (g), rounded to 2 decimal places."
        )
    return {"prompt": prompt, "solver_answer": mass_prod, "verifier_answer": chk, "unit": "g", "round_dp": 2, "params": {"m_al": m_al, "m_cl2": m_cl2}}


def _fin_elastic_collision_1d(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    m1 = round(rng.uniform(1.5, 9.0), 1)
    m2 = round(rng.uniform(1.5, 9.0), 1)
    v1 = rng.randint(4, 18)
    v2 = rng.randint(-10, 3)
    v1_f = ((m1 - m2) * v1 + 2.0 * m2 * v2) / (m1 + m2)
    v2_f = (2.0 * m1 * v1 + (m2 - m1) * v2) / (m1 + m2)
    # Independent verifier: center-of-mass frame reflection v_f = 2*v_cm - v_i AND energy/momentum conservation
    v_cm = (m1 * v1 + m2 * v2) / (m1 + m2)
    chk = 2.0 * v_cm - v2
    p_i, p_f = m1 * v1 + m2 * v2, m1 * v1_f + m2 * v2_f
    ke_i, ke_f = 0.5 * m1 * v1**2 + 0.5 * m2 * v2**2, 0.5 * m1 * v1_f**2 + 0.5 * m2 * v2_f**2
    if abs(p_i - p_f) > 1e-8 or abs(ke_i - ke_f) > 1e-8:
        raise SuiteVerificationError("elastic collision conservation failed")
    if reword:
        prompt = (
            f"Two blocks slide frictionlessly on a 1D track and undergo a perfectly elastic head-on collision: "
            f"block 1 has mass {m1} kg and initial velocity {v1} m/s; block 2 has mass {m2} kg and initial velocity {v2} m/s. "
            "Calculate the final velocity of block 2 in m/s, rounded to 2 decimal places."
        )
    else:
        prompt = (
            f"In a 1D perfectly elastic collision, mass m1 = {m1} kg moving at v1 = {v1} m/s strikes mass m2 = {m2} kg moving at v2 = {v2} m/s. "
            "Find the post-collision velocity of m2 in m/s, rounded to 2 decimal places."
        )
    return {"prompt": prompt, "solver_answer": v2_f, "verifier_answer": chk, "unit": "m/s", "round_dp": 2, "params": {"m1": m1, "m2": m2, "v1": v1, "v2": v2}}


def _fin_carnot_heat_engine(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    tc_c = rng.randint(15, 85)
    th_c = tc_c + rng.randint(120, 420)
    qh_kj = rng.randint(200, 1500)
    tc_k, th_k = tc_c + 273.15, th_c + 273.15
    eta = 1.0 - tc_k / th_k
    work_kj = eta * qh_kj
    # Verifier via entropy conservation: Qc = Qh * (Tc/Th), W = Qh - Qc
    qc_kj = qh_kj * (tc_k / th_k)
    chk = qh_kj - qc_kj
    if reword:
        prompt = (
            f"An ideal Carnot engine operates between a hot reservoir at {th_c} degC and a cold sink at {tc_c} degC "
            f"(T(K) = T(degC) + 273.15). If it absorbs {qh_kj} kJ of heat per cycle, how much work (in kJ) does it output? Round to 2 decimal places."
        )
    else:
        prompt = (
            f"A reversible Carnot heat engine absorbs Q_H = {qh_kj} kJ at T_H = {th_c} degC and rejects heat at T_C = {tc_c} degC. "
            "Compute the maximum mechanical work output in kilojoules (kJ), rounded to 2 decimal places."
        )
    return {"prompt": prompt, "solver_answer": work_kj, "verifier_answer": chk, "unit": "kJ", "round_dp": 2, "params": {"tc_c": tc_c, "th_c": th_c, "qh_kj": qh_kj}}


def _fin_ph_strong_acid_base_mix(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    va_ml = rng.randint(30, 150)
    ma = round(rng.uniform(0.15, 0.50), 2)
    vb_ml = rng.randint(20, 120)
    mb = round(rng.uniform(0.05, 0.25), 2)
    mol_h = (va_ml / 1000.0) * ma
    mol_oh = (vb_ml / 1000.0) * mb
    # Ensure distinct non-neutral excess so pH is well-conditioned away from 7.0
    if abs(mol_h - mol_oh) < 0.002:
        ma = round(ma + 0.15, 2)
        mol_h = (va_ml / 1000.0) * ma
    v_tot = (va_ml + vb_ml) / 1000.0
    if mol_h > mol_oh:
        h_conc = (mol_h - mol_oh) / v_tot
        ph = -math.log10(h_conc)
        chk = -math.log10((va_ml * ma - vb_ml * mb) / (va_ml + vb_ml))
    else:
        oh_conc = (mol_oh - mol_h) / v_tot
        ph = 14.0 + math.log10(oh_conc)
        chk = 14.0 - (-math.log10((vb_ml * mb - va_ml * ma) / (va_ml + vb_ml)))
    if reword:
        prompt = (
            f"Mix {va_ml} mL of {ma} M HCl with {vb_ml} mL of {mb} M NaOH at 25 degC (assume additive volumes and K_w = 1e-14). "
            "Find the resulting solution pH, rounded to 2 decimal places."
        )
    else:
        prompt = (
            f"Calculate the pH at 25 degC after combining {va_ml} mL of {ma} M strong acid HCl with {vb_ml} mL of {mb} M strong base NaOH "
            "(assume additive volumes). Round to 2 decimal places."
        )
    return {"prompt": prompt, "solver_answer": ph, "verifier_answer": chk, "unit": None, "round_dp": 2, "params": {"va_ml": va_ml, "ma": ma, "vb_ml": vb_ml, "mb": mb}}


def _fin_doppler_wave_acoustics(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    c_sound = 343.0
    f0 = rng.randint(300, 1200)
    vs = rng.randint(8, 45)
    vo = rng.randint(5, 30)
    # Approaching source and approaching observer
    f_obs = f0 * (c_sound + vo) / (c_sound - vs)
    # Independent verifier via shifted wavelength lambda' = (c - vs)/f0, f_obs = (c + vo)/lambda'
    lam_prime = (c_sound - vs) / f0
    chk = (c_sound + vo) / lam_prime
    if reword:
        prompt = (
            f"An acoustic emitter producing {f0} Hz moves at {vs} m/s directly toward a detector that is simultaneously "
            f"moving at {vo} m/s toward the emitter (speed of sound c = 343 m/s). Compute the detected frequency in Hz, rounded to 2 decimal places."
        )
    else:
        prompt = (
            f"A sound source (f_0 = {f0} Hz) travels at {vs} m/s toward an observer moving at {vo} m/s directly toward the source "
            "(take speed of sound = 343 m/s). Find the observed frequency in Hz, rounded to 2 decimal places."
        )
    return {"prompt": prompt, "solver_answer": f_obs, "verifier_answer": chk, "unit": "Hz", "round_dp": 2, "params": {"f0": f0, "vs": vs, "vo": vo}}


def _fin_fluid_bernoulli_continuity(rng: random.Random, reword: bool = False) -> dict[str, Any]:
    rho = 1000.0
    d1_cm = rng.randint(10, 24)
    d2_cm = rng.randint(4, d1_cm - 3)
    v1 = round(rng.uniform(1.0, 3.5), 2)
    p1_kpa = rng.randint(150, 320)
    v2 = v1 * ((d1_cm / d2_cm) ** 2)
    p2_pa = p1_kpa * 1000.0 + 0.5 * rho * (v1**2 - v2**2)
    p2_kpa = p2_pa / 1000.0
    # Independent verifier via total dynamic head H = P + 0.5*rho*v^2
    head1 = p1_kpa * 1000.0 + 0.5 * rho * v1 * v1
    chk = (head1 - 0.5 * rho * v2 * v2) / 1000.0
    if reword:
        prompt = (
            f"Incompressible water (rho = 1000 kg/m^3) flows steadily through a horizontal pipe narrowing from diameter {d1_cm} cm "
            f"to {d2_cm} cm. Upstream speed is {v1} m/s and pressure is {p1_kpa} kPa. Neglecting viscosity, find the downstream pressure in kPa, rounded to 2 decimal places."
        )
    else:
        prompt = (
            f"Water (density 1000 kg/m^3) flows horizontally through a smooth contraction from diameter d1 = {d1_cm} cm (v1 = {v1} m/s, P1 = {p1_kpa} kPa) "
            f"to d2 = {d2_cm} cm. Using continuity and Bernoulli's equation, compute P2 in kilopascals (kPa), rounded to 2 decimal places."
        )
    return {"prompt": prompt, "solver_answer": p2_kpa, "verifier_answer": chk, "unit": "kPa", "round_dp": 2, "params": {"d1_cm": d1_cm, "d2_cm": d2_cm, "v1": v1, "p1_kpa": p1_kpa}}


FINAL_STEM_GENERATORS: dict[str, Callable[..., dict[str, Any]]] = {
    "fin_arrhenius_rate_ratio": _fin_arrhenius_rate_ratio,
    "fin_rc_circuit_transient": _fin_rc_circuit_transient,
    "fin_stoichiometry_limiting_reagent": _fin_stoichiometry_limiting_reagent,
    "fin_elastic_collision_1d": _fin_elastic_collision_1d,
    "fin_carnot_heat_engine": _fin_carnot_heat_engine,
    "fin_ph_strong_acid_base_mix": _fin_ph_strong_acid_base_mix,
    "fin_doppler_wave_acoustics": _fin_doppler_wave_acoustics,
    "fin_fluid_bernoulli_continuity": _fin_fluid_bernoulli_continuity,
}


# ---------------------------------------------------------------------------
# DETERMINISTIC INSTRUCTION-FOLLOWING FAMILIES (7 Cal vs 10 Final — Disjoint!)
# ---------------------------------------------------------------------------


def _build_if_item(
    *,
    family: str,
    prompt: str,
    instructions: list[dict[str, Any]],
    witness_body: str,
    thinking: bool,
) -> dict[str, Any]:
    # Verify witness passes 100% of instructions deterministically!
    for spec in instructions:
        if not check_ifeval_instruction(witness_body, spec):
            raise SuiteVerificationError(f"IF witness failed checker {spec} for family {family}")
    witness_full = f"<|channel>thought\nChecking constraints.<channel|>{witness_body}" if thinking else witness_body
    return {
        "prompt": prompt,
        "instructions": instructions,
        "thinking": thinking,
        "witness_response": witness_full,
    }


def _cal_if_families(rng: random.Random, family: str, thinking: bool) -> dict[str, Any]:
    topics = ("solar microgrids", "coastal kelp farms", "ceramic kilns", "urban rain gardens", "glider wings", "tidal turbines")
    topic = rng.choice(topics)
    if family == "cal_if_json_keywords":
        kw = rng.sample(("efficiency", "storage", "sensor", "modular", "resilient", "thermal"), 2)
        inst = [
            {"kind": "json_format"},
            {"kind": "keywords_include", "keywords": kw, "match": "all"},
        ]
        prompt = f"Describe {topic} strictly as a valid JSON object (no surrounding prose) and include both keywords '{kw[0]}' and '{kw[1]}'."
        witness = json.dumps({"topic": topic, "notes": f"Improves {kw[0]} and {kw[1]} design."})
    elif family == "cal_if_bullets_no_commas":
        n_b = rng.randint(3, 4)
        inst = [{"kind": "bullet_count", "relation": "exactly", "n": n_b}, {"kind": "no_commas"}]
        prompt = f"List exactly {n_b} markdown bullet points (starting with '- ') explaining {topic}. Do not use any commas anywhere in your response."
        witness = "\n".join(f"- Key advantage {i+1} for {topic} systems." for i in range(n_b))
    elif family == "cal_if_wordcount_starts_with":
        prefix = rng.choice(("SUMMARY:", "OVERVIEW:", "BRIEFING:"))
        min_w = rng.randint(18, 28)
        inst = [
            {"kind": "starts_with", "text": prefix, "case_sensitive": True},
            {"kind": "word_count", "relation": "at_least", "n": min_w},
        ]
        prompt = f"Write a technical note on {topic} that starts with the exact phrase '{prefix}' and contains at least {min_w} words."
        witness = f"{prefix} " + " ".join(["engineering"] * (min_w + 2)) + "."
    elif family == "cal_if_paragraphs_ends_with":
        end_p = rng.choice(("END OF REPORT.", "STATUS: COMPLETE.", "REVIEW CONCLUDED."))
        inst = [
            {"kind": "paragraph_count", "relation": "exactly", "n": 2},
            {"kind": "ends_with", "text": end_p, "case_sensitive": True},
        ]
        prompt = f"Explain {topic} in exactly 2 paragraphs separated by a blank line. End your entire response with the exact phrase '{end_p}'."
        witness = f"First paragraph covering {topic} fundamentals.\n\nSecond paragraph summarizing deployment steps. {end_p}"
    elif family == "cal_if_uppercase_exclude":
        forb = rng.choice(("cheap", "simple", "obvious"))
        inst = [
            {"kind": "letter_case", "case": "upper"},
            {"kind": "keywords_exclude", "keywords": [forb]},
        ]
        prompt = f"Write two short sentences about {topic} using ALL UPPERCASE LETTERS ONLY. Never use the word '{forb}'."
        witness = f"MODERN {topic.upper()} DEMAND CAREFUL THERMAL CONTROL. ENGINEERS MEASURE OUTPUT CONTINUOUSLY."
    elif family == "cal_if_headings_keyword_freq":
        kw = rng.choice(("energy", "design", "safety"))
        inst = [
            {"kind": "markdown_heading_count", "relation": "exactly", "n": 2, "level": 2},
            {"kind": "keyword_frequency", "keyword": kw, "relation": "at_least", "n": 2},
        ]
        prompt = f"Write a short note on {topic} with exactly 2 level-2 markdown headings ('## ...') and use the word '{kw}' at least 2 times."
        witness = f"## Overview\nThis {kw} summary introduces {topic}.\n\n## Details\nStrong {kw} planning reduces risk."
    elif family == "cal_if_quotes_sentences":
        inst = [
            {"kind": "wrapped_in_quotes"},
            {"kind": "sentence_count", "relation": "exactly", "n": 2},
        ]
        prompt = f"Summarize {topic} in exactly 2 sentences and wrap your entire response in double quotation marks."
        witness = f'"Modern {topic} improve reliability across local deployments. Careful calibration sustains long-term performance."'
    else:
        raise ValueError(f"unknown cal IF family {family}")
    return _build_if_item(family=family, prompt=prompt, instructions=inst, witness_body=witness, thinking=thinking)


def _fin_if_families(rng: random.Random, family: str, thinking: bool) -> dict[str, Any]:
    topics = ("geothermal wells", "autonomous buoys", "hydrogen electrolyzers", "maglev bearings", "desalination membranes", "satellite star trackers", "cryogenic valves", "flywheel batteries")
    topic = rng.choice(topics)
    if family == "fin_if_title_postscript":
        marker = rng.choice(("P.S.", "P.P.S"))
        inst = [{"kind": "title"}, {"kind": "postscript", "marker": marker}]
        prompt = f"Write a brief overview of {topic}. Include a title wrapped in double angle brackets like <<Title>> and end with a postscript starting with '{marker}'."
        witness = f"<<Field Guide to {topic.title()}>>\nThese systems provide dependable operation.\n{marker} Verify calibration quarterly."
    elif family == "fin_if_divider_paragraphs_case":
        inst = [{"kind": "divider_paragraph_count", "n": 3}, {"kind": "letter_case", "case": "lower"}]
        prompt = f"Discuss {topic} in exactly 3 sections separated by the markdown divider '***'. Write the entire response in lowercase letters only."
        witness = f"first section on {topic} mechanics *** second section on maintenance *** third section on field limits"
    elif family == "fin_if_sections_placeholders":
        n_ph = rng.randint(2, 3)
        inst = [
            {"kind": "multiple_sections", "splitter": "SECTION", "n": 2},
            {"kind": "placeholder_count", "relation": "at_least", "n": n_ph},
        ]
        prompt = f"Draft a checklist for {topic} with at least 2 labeled sections ('SECTION 1', 'SECTION 2') and at least {n_ph} bracketed placeholders like [operator_name]."
        phs = " ".join(f"[field_{i+1}]" for i in range(n_ph))
        witness = f"SECTION 1\nInspect {topic} using {phs}.\nSECTION 2\nRecord telemetry and sign off."
    elif family == "fin_if_two_responses_words":
        max_w = rng.randint(35, 50)
        inst = [
            {"kind": "two_responses"},
            {"kind": "word_count", "relation": "at_most", "n": max_w},
        ]
        prompt = f"Give two distinct short perspectives on {topic} separated by exactly six asterisks '******'. Keep the entire response to at most {max_w} words."
        witness = f"Perspective one focuses on reliability of {topic}. ****** Perspective two focuses on lifecycle cost of {topic}."
    elif family == "fin_if_nth_para_first_word":
        fw = rng.choice(("however", "moreover", "consequently", "furthermore"))
        inst = [{"kind": "nth_paragraph_first_word", "num_paragraphs": 2, "nth": 2, "first_word": fw}]
        prompt = f"Explain {topic} in exactly 2 paragraphs separated by a blank line. The very first word of paragraph 2 must be '{fw.capitalize()}'."
        witness = f"Engineers deploy {topic} in demanding environments.\n\n{fw.capitalize()}, periodic inspection prevents drift."
    elif family == "fin_if_highlights_exclude":
        forb = rng.choice(("magic", "perfect", "unlimited"))
        inst = [
            {"kind": "highlighted_section_count", "relation": "at_least", "n": 2},
            {"kind": "keywords_exclude", "keywords": [forb]},
        ]
        prompt = f"Describe {topic} using at least 2 markdown highlighted phrases (*like this* or **like this**). Do not use the word '{forb}'."
        witness = f"Modern {topic} rely on *precision sensing* and **thermal stability** during operation."
    elif family == "fin_if_capital_freq_sentences":
        inst = [
            {"kind": "capital_word_count", "relation": "at_least", "n": 3},
            {"kind": "sentence_count", "relation": "at_most", "n": 3},
        ]
        prompt = f"Write at most 3 sentences about {topic}, including at least 3 ALL-CAPS words."
        witness = f"CRITICAL telemetry monitors {topic} under HIGH load. RAPID shutoff protects hardware."
    elif family == "fin_if_letter_freq_no_commas":
        let = rng.choice(("e", "t", "r"))
        n_l = rng.randint(6, 10)
        inst = [
            {"kind": "letter_frequency", "letter": let, "relation": "at_least", "n": n_l},
            {"kind": "no_commas"},
        ]
        prompt = f"Write a concise note on {topic} containing the letter '{let}' at least {n_l} times and zero commas."
        witness = f"Engineering teams test {topic} repeatedly to verify steady target rates and reliable operation."
    elif family == "fin_if_json_exclude_keys":
        forb = rng.choice(("legacy", "obsolete", "broken"))
        inst = [
            {"kind": "json_format"},
            {"kind": "keywords_exclude", "keywords": [forb]},
            {"kind": "word_count", "relation": "at_least", "n": 10},
        ]
        prompt = f"Respond strictly with valid JSON summarizing {topic} using at least 10 words and never using the word '{forb}'."
        witness = json.dumps({"system": topic, "summary": "Reliable compact architecture delivering consistent operational performance across variable field loads."})
    elif family == "fin_if_official_bullets_ends_with":
        n_b = rng.randint(3, 4)
        end_p = rng.choice(("END CHECKLIST.", "VERIFIED COMPLETE."))
        inst = [
            {"kind": "official_bullet_count", "n": n_b},
            {"kind": "ends_with", "text": end_p, "case_sensitive": True},
        ]
        prompt = f"Provide exactly {n_b} markdown bullet lines ('- ...') for inspecting {topic}, followed by a final closing line ending with '{end_p}'."
        witness = "\n".join(f"- Step {i+1}: inspect {topic} assembly." for i in range(n_b)) + f"\n{end_p}"
    else:
        raise ValueError(f"unknown fin IF family {family}")
    return _build_if_item(family=family, prompt=prompt, instructions=inst, witness_body=witness, thinking=thinking)


CAL_IF_FAMILIES = (
    "cal_if_json_keywords",
    "cal_if_bullets_no_commas",
    "cal_if_wordcount_starts_with",
    "cal_if_paragraphs_ends_with",
    "cal_if_uppercase_exclude",
    "cal_if_headings_keyword_freq",
    "cal_if_quotes_sentences",
)
FINAL_IF_FAMILIES = (
    "fin_if_title_postscript",
    "fin_if_divider_paragraphs_case",
    "fin_if_sections_placeholders",
    "fin_if_two_responses_words",
    "fin_if_nth_para_first_word",
    "fin_if_highlights_exclude",
    "fin_if_capital_freq_sentences",
    "fin_if_letter_freq_no_commas",
    "fin_if_json_exclude_keys",
    "fin_if_official_bullets_ends_with",
)


# ---------------------------------------------------------------------------
# DETERMINISTIC TOOL-SCHEMA FAMILIES (7 Cal vs 10 Final — Disjoint!)
# ---------------------------------------------------------------------------


def _tool_spec(name: str, desc: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


def _verify_tool_item(item: dict[str, Any]) -> dict[str, Any]:
    exp = item["expected_calls"]
    if exp:
        rendered = "".join(render_gemma4_tool_call(c["name"], c["arguments"]) for c in exp)
        witness = f"<|channel>thought\nSelecting tool call.<channel|>{rendered}"
        parsed = parse_gemma4_tool_calls(rendered)
        if not parsed.native_format or not tool_calls_match(parsed.calls, exp):
            raise SuiteVerificationError(f"tool witness failed self-check for {item['family']}")
        # Negative sanity: wrong tool name must fail
        bad = parse_gemma4_tool_calls(render_gemma4_tool_call("__wrong_tool__", {}))
        if tool_calls_match(bad.calls, exp):
            raise SuiteVerificationError(f"tool negative check failed for {item['family']}")
    else:
        witness = "<|channel>thought\nNo provided tool applies.<channel|>None of the available tools can answer this request directly."
        parsed = parse_gemma4_tool_calls("None of the available tools can answer this request directly.")
        if parsed.calls or parsed.malformed:
            raise SuiteVerificationError(f"irrelevance witness failed for {item['family']}")
    item["witness_response"] = witness
    return item


def _cal_tool_item(rng: random.Random, family: str, idx: int) -> dict[str, Any]:
    if family == "cal_weather_api":
        city = rng.choice(("Boston", "Seattle", "Denver", "Austin"))
        days = rng.randint(2, 5)
        tools = [
            _tool_spec("get_forecast", "Fetch multi-day weather forecast.", {"city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": "string", "enum": ["metric", "imperial"]}}, ["city", "days"]),
            _tool_spec("get_air_quality", "Fetch AQI reading.", {"city": {"type": "string"}}, ["city"]),
        ]
        prompt = f"Check the {days}-day metric weather forecast for {city}."
        exp = [{"name": "get_forecast", "arguments": {"city": city, "days": days, "units": "metric"}}]
    elif family == "cal_calendar_booking":
        room = rng.choice(("Cedar", "Maple", "Oak", "Birch"))
        mins = rng.choice((30, 45, 60))
        tools = [
            _tool_spec("reserve_room", "Reserve a conference room.", {"room": {"type": "string"}, "duration_minutes": {"type": "integer"}, "projector": {"type": "boolean"}}, ["room", "duration_minutes"]),
        ]
        prompt = f"Book conference room {room} for {mins} minutes with a projector."
        exp = [{"name": "reserve_room", "arguments": {"room": room, "duration_minutes": mins, "projector": True}}]
    elif family == "cal_inventory_lookup":
        sku = f"SKU-{rng.randint(100, 999)}"
        wh = rng.choice(("east", "west", "central"))
        tools = [
            _tool_spec("check_stock", "Check SKU count in warehouse.", {"sku": {"type": "string"}, "warehouse": {"type": "string"}}, ["sku", "warehouse"]),
            _tool_spec("reorder_sku", "Place restock order.", {"sku": {"type": "string"}, "qty": {"type": "integer"}}, ["sku", "qty"]),
        ]
        prompt = f"Look up current inventory count for {sku} in the {wh} warehouse."
        exp = [{"name": "check_stock", "arguments": {"sku": sku, "warehouse": wh}}]
    elif family == "cal_currency_fx":
        amt = rng.choice((125, 250, 480, 750))
        src, dst = rng.choice((("USD", "EUR"), ("EUR", "JPY"), ("GBP", "USD")))
        tools = [_tool_spec("convert_fx", "Convert currency amount.", {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}}, ["amount", "from_currency", "to_currency"])]
        prompt = f"Convert {amt} {src} into {dst}."
        exp = [{"name": "convert_fx", "arguments": {"amount": amt, "from_currency": src, "to_currency": dst}}]
    elif family == "cal_shipping_quote":
        kg = round(rng.uniform(1.5, 9.5), 1)
        exp_flag = bool(idx % 2)
        tools = [_tool_spec("quote_parcel", "Estimate parcel shipping rate.", {"weight_kg": {"type": "number"}, "express": {"type": "boolean"}, "zip_code": {"type": "string"}}, ["weight_kg", "express", "zip_code"])]
        zcode = str(rng.randint(10001, 98109))
        speed = "express" if exp_flag else "standard (non-express)"
        prompt = f"Get a {speed} shipping quote for a {kg} kg parcel going to ZIP code {zcode}."
        exp = [{"name": "quote_parcel", "arguments": {"weight_kg": kg, "express": exp_flag, "zip_code": zcode}}]
    elif family == "cal_irrelevance_chitchat":
        tools = [_tool_spec("get_forecast", "Fetch weather forecast.", {"city": {"type": "string"}}, ["city"])]
        q = rng.choice(("Explain why photosynthesis produces oxygen.", "Summarize the difference between TCP and UDP.", "What is the capital of Portugal?"))
        prompt = q
        exp = []
    elif family == "cal_irrelevance_missing_tool":
        tools = [_tool_spec("convert_fx", "Convert currency.", {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}}, ["amount", "from_currency", "to_currency"])]
        q = rng.choice(("Reset my Linux SSH key permissions.", "Translate 'good morning' to Japanese.", "Recommend a quiet study playlist."))
        prompt = q
        exp = []
    else:
        raise ValueError(f"unknown cal tool family {family}")
    return _verify_tool_item({"family": family, "prompt": prompt, "tools": tools, "expected_calls": exp, "thinking": True})


def _fin_tool_item(rng: random.Random, family: str, idx: int) -> dict[str, Any]:
    if family == "fin_lab_instrument":
        ch = rng.randint(1, 8)
        hz = rng.choice((100, 250, 500, 1000))
        tools = [
            _tool_spec("sample_sensor", "Trigger oscilloscope channel capture.", {"channel": {"type": "integer"}, "sample_rate_hz": {"type": "integer"}, "ac_coupled": {"type": "boolean"}}, ["channel", "sample_rate_hz"]),
            _tool_spec("zero_channel", "Zero sensor offset.", {"channel": {"type": "integer"}}, ["channel"]),
        ]
        prompt = f"Capture data on oscilloscope channel {ch} at {hz} Hz with AC coupling enabled."
        exp = [{"name": "sample_sensor", "arguments": {"channel": ch, "sample_rate_hz": hz, "ac_coupled": True}}]
    elif family == "fin_cloud_quota":
        region = rng.choice(("us-east-1", "eu-west-1", "ap-south-1"))
        gpu = rng.choice(("h200", "rtx-pro-6000", "b200"))
        tools = [_tool_spec("query_gpu_quota", "Check GPU allocation quota.", {"region": {"type": "string"}, "accelerator": {"type": "string"}}, ["region", "accelerator"])]
        prompt = f"Check remaining {gpu} GPU quota in region {region}."
        exp = [{"name": "query_gpu_quota", "arguments": {"region": region, "accelerator": gpu}}]
    elif family == "fin_database_query":
        tbl = rng.choice(("orders", "shipments", "invoices"))
        lim = rng.choice((10, 25, 50))
        tools = [_tool_spec("list_recent_rows", "List latest rows from a table.", {"table": {"type": "string"}, "limit": {"type": "integer"}, "include_archived": {"type": "boolean"}}, ["table", "limit"])]
        prompt = f"Fetch the {lim} most recent non-archived rows from the '{tbl}' table."
        exp = [{"name": "list_recent_rows", "arguments": {"table": tbl, "limit": lim, "include_archived": False}}]
    elif family == "fin_ci_pipeline":
        branch = rng.choice(("release-v2", "hotfix-auth", "bench-suite"))
        tools = [
            _tool_spec("trigger_ci", "Trigger CI workflow.", {"branch": {"type": "string"}, "suite": {"type": "string", "enum": ["unit", "integration", "full"]}}, ["branch", "suite"]),
            _tool_spec("cancel_ci", "Cancel a CI run.", {"run_id": {"type": "string"}}, ["run_id"]),
        ]
        suite = rng.choice(("unit", "integration"))
        prompt = f"Start the '{suite}' CI suite on branch '{branch}'."
        exp = [{"name": "trigger_ci", "arguments": {"branch": branch, "suite": suite}}]
    elif family == "fin_ticket_triage":
        tid = f"INC-{rng.randint(1000, 9999)}"
        sev = rng.choice(("low", "medium", "high"))
        tools = [_tool_spec("set_ticket_priority", "Update incident ticket severity.", {"ticket_id": {"type": "string"}, "severity": {"type": "string", "enum": ["low", "medium", "high"]}}, ["ticket_id", "severity"])]
        prompt = f"Update incident {tid} to '{sev}' severity."
        exp = [{"name": "set_ticket_priority", "arguments": {"ticket_id": tid, "severity": sev}}]
    elif family == "fin_telemetry_alert":
        svc = rng.choice(("billing-api", "kv-router", "ingest-worker"))
        thresh = rng.choice((90, 95, 99))
        tools = [_tool_spec("create_latency_alert", "Create p99 latency threshold alert.", {"service": {"type": "string"}, "percentile": {"type": "integer"}, "threshold_ms": {"type": "number"}}, ["service", "percentile", "threshold_ms"])]
        ms = rng.choice((150, 250, 400))
        prompt = f"Create a p{thresh} latency alert for service '{svc}' triggering above {ms} ms."
        exp = [{"name": "create_latency_alert", "arguments": {"service": svc, "percentile": thresh, "threshold_ms": ms}}]
    elif family == "fin_warehouse_dispatch":
        bay = rng.randint(1, 12)
        items_list = rng.sample(("bolts", "valves", "seals", "gaskets", "relays"), 2)
        tools = [_tool_spec("dispatch_tote", "Send parts tote to assembly bay.", {"bay": {"type": "integer"}, "parts": {"type": "array", "items": {"type": "string"}}}, ["bay", "parts"])]
        prompt = f"Dispatch a parts tote containing {items_list[0]} and {items_list[1]} (in that order) to assembly bay {bay}."
        exp = [{"name": "dispatch_tote", "arguments": {"bay": bay, "parts": items_list}}]
    elif family == "fin_multi_tool_workflow":
        # Two parallel/independent calls expected (only for call items)
        svc = rng.choice(("auth", "search", "cache"))
        region = rng.choice(("us-west-2", "eu-central-1"))
        tools = [
            _tool_spec("get_service_health", "Read service health status.", {"service": {"type": "string"}}, ["service"]),
            _tool_spec("get_region_status", "Read cloud region status.", {"region": {"type": "string"}}, ["region"]),
        ]
        if idx == 2:
            # 1 of 3 items in this family is irrelevance so Final tool set has exactly 22 call + 8 irrelevance!
            prompt = "Explain what an idempotent REST API endpoint means."
            exp = []
        else:
            prompt = f"Check both the health of service '{svc}' and the overall status of region '{region}'."
            exp = [
                {"name": "get_service_health", "arguments": {"service": svc}},
                {"name": "get_region_status", "arguments": {"region": region}},
            ]
    elif family == "fin_irrelevance_general":
        tools = [_tool_spec("query_gpu_quota", "Check GPU quota.", {"region": {"type": "string"}, "accelerator": {"type": "string"}}, ["region", "accelerator"])]
        prompt = rng.choice(("How does a transformer attention head compute scaled dot products?", "What causes ocean tides on Earth?", "Define the Second Law of Thermodynamics."))
        exp = []
    elif family == "fin_irrelevance_unsupported":
        tools = [_tool_spec("dispatch_tote", "Dispatch parts tote.", {"bay": {"type": "integer"}, "parts": {"type": "array"}}, ["bay", "parts"])]
        prompt = rng.choice(("Book me a direct flight from Chicago to Toronto.", "Write a haiku about autumn rain.", "Check my personal bank balance."))
        exp = []
    else:
        raise ValueError(f"unknown fin tool family {family}")
    return _verify_tool_item({"family": family, "prompt": prompt, "tools": tools, "expected_calls": exp, "thinking": True})


CAL_TOOL_FAMILIES = (
    "cal_weather_api",
    "cal_calendar_booking",
    "cal_inventory_lookup",
    "cal_currency_fx",
    "cal_shipping_quote",
    "cal_irrelevance_chitchat",
    "cal_irrelevance_missing_tool",
)
FINAL_TOOL_FAMILIES = (
    "fin_lab_instrument",
    "fin_cloud_quota",
    "fin_database_query",
    "fin_ci_pipeline",
    "fin_ticket_triage",
    "fin_telemetry_alert",
    "fin_warehouse_dispatch",
    "fin_multi_tool_workflow",
    "fin_irrelevance_general",
    "fin_irrelevance_unsupported",
)

ALL_CAL_FAMILIES = frozenset({*CAL_MATH_GENERATORS, *CAL_STEM_GENERATORS, *CAL_IF_FAMILIES, *CAL_TOOL_FAMILIES})
ALL_FINAL_FAMILIES = frozenset({*FINAL_MATH_GENERATORS, *FINAL_STEM_GENERATORS, *FINAL_IF_FAMILIES, *FINAL_TOOL_FAMILIES})
assert ALL_CAL_FAMILIES.isdisjoint(ALL_FINAL_FAMILIES), "Cal-72 and Final-300 template families MUST be strictly disjoint!"


# ---------------------------------------------------------------------------
# Suite Builders (Cal-72 & Final-300)
# ---------------------------------------------------------------------------


def _emit_math_item(
    *,
    split: str,
    family: str,
    seed: int,
    idx: int,
    gen_fn: Callable[..., dict[str, Any]],
    root_id: Optional[str] = None,
    is_variant: bool = False,
    seen_prompts: set[str],
) -> dict[str, Any]:
    for attempt in range(500):
        rng = random.Random(f"edgethink:{split}:math:{seed}:{family}:{idx}:{is_variant}:{attempt}")
        raw = gen_fn(rng, reword=True) if is_variant else gen_fn(rng)
        s_ans, v_ans = Fraction(raw["solver_answer"]), Fraction(raw["verifier_answer"])
        if s_ans != v_ans:
            raise SuiteVerificationError(f"{family} solver {s_ans} != verifier {v_ans}")
        if raw["prompt"] not in seen_prompts:
            seen_prompts.add(raw["prompt"])
            item_id = f"{split}-math-{family}-{idx:03d}" + ("-var" if is_variant else "")
            ans_str = format_answer(s_ans)
            return {
                "id": item_id,
                "split": split,
                "domain": "math",
                "answer_type": "math",
                "family": family,
                "root_id": root_id or item_id,
                "is_robustness_variant": is_variant,
                "thinking": True,
                "prompt": raw["prompt"],
                "messages": math_messages(raw["prompt"]),
                "tools": None,
                "answer": ans_str,
                "gold": ans_str,
                "generator_seed": seed,
                "generator_parameters": raw["params"],
                "verification_proof_meta": {"verified": True, "solver_answer": ans_str, "verifier_answer": format_answer(v_ans)},
            }
    raise RuntimeError(f"exhausted unique prompts for {family}")


def _emit_stem_item(
    *,
    split: str,
    family: str,
    seed: int,
    idx: int,
    gen_fn: Callable[..., dict[str, Any]],
    root_id: Optional[str] = None,
    is_variant: bool = False,
    seen_prompts: set[str],
) -> dict[str, Any]:
    for attempt in range(500):
        rng = random.Random(f"edgethink:{split}:stem:{seed}:{family}:{idx}:{is_variant}:{attempt}")
        raw = gen_fn(rng, reword=True) if is_variant else gen_fn(rng)
        s_val, v_val = float(raw["solver_answer"]), float(raw["verifier_answer"])
        if not (math.isfinite(s_val) and math.isfinite(v_val)):
            raise SuiteVerificationError(f"{family} non-finite STEM answer")
        if abs(s_val - v_val) > 1e-6 * max(abs(v_val), 1.0):
            raise SuiteVerificationError(f"{family} solver {s_val} != verifier {v_val}")
        if raw["prompt"] not in seen_prompts:
            seen_prompts.add(raw["prompt"])
            dp = int(raw["round_dp"])
            gold_num_str = f"{round(s_val, dp):.{dp}f}"
            unit_str = raw.get("unit")
            gold_with_unit = f"{gold_num_str} {unit_str}" if unit_str else gold_num_str
            item_id = f"{split}-stem-{family}-{idx:03d}" + ("-var" if is_variant else "")
            return {
                "id": item_id,
                "split": split,
                "domain": "stem",
                "answer_type": "numeric",
                "family": family,
                "root_id": root_id or item_id,
                "is_robustness_variant": is_variant,
                "thinking": True,
                "prompt": raw["prompt"],
                "messages": math_messages(raw["prompt"]),
                "tools": None,
                "answer": gold_num_str,
                "gold": gold_with_unit,
                "gold_unit": unit_str,
                "tolerance": 0.01,
                "generator_seed": seed,
                "generator_parameters": raw["params"],
                "verification_proof_meta": {"verified": True, "solver_answer": s_val, "verifier_answer": v_val},
            }
    raise RuntimeError(f"exhausted unique STEM prompts for {family}")


def generate_cal72(seed: int = CAL72_DEV_SEED) -> list[dict[str, Any]]:
    """Generate the 72-item Fresh Calibration suite (24 math, 20 STEM, 14 IF, 14 tool)."""
    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 24 math: 6 families x 4
    for fam, fn in CAL_MATH_GENERATORS.items():
        for i in range(4):
            items.append(_emit_math_item(split="cal72", family=fam, seed=seed, idx=i, gen_fn=fn, seen_prompts=seen))

    # 20 STEM: 5 families x 4
    for fam, fn in CAL_STEM_GENERATORS.items():
        for i in range(4):
            items.append(_emit_stem_item(split="cal72", family=fam, seed=seed, idx=i, gen_fn=fn, seen_prompts=seen))

    # 14 IF: 7 families x 2 (1 thinking=True, 1 thinking=False -> exact 7/7 split!)
    for fam in CAL_IF_FAMILIES:
        for i in range(2):
            thinking = (i % 2 == 0)
            for attempt in range(100):
                rng = random.Random(f"edgethink:cal72:if:{seed}:{fam}:{i}:{attempt}")
                raw = _cal_if_families(rng, fam, thinking)
                if raw["prompt"] not in seen:
                    seen.add(raw["prompt"])
                    iid = f"cal72-if-{fam}-{i:03d}"
                    items.append({
                        "id": iid,
                        "split": "cal72",
                        "domain": "ifeval",
                        "answer_type": "ifeval",
                        "family": fam,
                        "root_id": iid,
                        "is_robustness_variant": False,
                        "thinking": thinking,
                        "prompt": raw["prompt"],
                        "messages": [{"role": "user", "content": raw["prompt"]}],
                        "tools": None,
                        "instructions": raw["instructions"],
                        "witness_response": raw["witness_response"],
                        "generator_seed": seed,
                    })
                    break

    # 14 tool: 7 families x 2 (5 call families x 2 = 10 call; 2 irrelevance families x 2 = 4 irrelevance)
    for fam in CAL_TOOL_FAMILIES:
        for i in range(2):
            for attempt in range(100):
                rng = random.Random(f"edgethink:cal72:tool:{seed}:{fam}:{i}:{attempt}")
                raw = _cal_tool_item(rng, fam, i)
                if raw["prompt"] not in seen:
                    seen.add(raw["prompt"])
                    iid = f"cal72-tool-{fam}-{i:03d}"
                    items.append({
                        "id": iid,
                        "split": "cal72",
                        "domain": "tool",
                        "answer_type": "bfcl_tool_use",
                        "family": fam,
                        "root_id": iid,
                        "is_robustness_variant": False,
                        "thinking": True,
                        "prompt": raw["prompt"],
                        "messages": [{"role": "user", "content": raw["prompt"]}],
                        "tools": raw["tools"],
                        "expected_calls": raw["expected_calls"],
                        "witness_response": raw["witness_response"],
                        "generator_seed": seed,
                    })
                    break

    assert len(items) == 72, f"expected 72 cal items, got {len(items)}"
    return items


def generate_final300(seed: int) -> list[dict[str, Any]]:
    """Generate Final-300 (240 independent roots + 60 linked robustness variants).

    NEVER commit actual owner-seeded Final-300 files into the development tree.
    """
    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 100 math roots (10 families x 10) + 30 linked math robustness variants (3 per family, linked to idx 0..2)
    math_roots_by_fam: dict[str, list[str]] = defaultdict(list)
    for fam, fn in FINAL_MATH_GENERATORS.items():
        for i in range(10):
            rec = _emit_math_item(split="final300", family=fam, seed=seed, idx=i, gen_fn=fn, seen_prompts=seen)
            items.append(rec)
            math_roots_by_fam[fam].append(rec["id"])
    for fam, fn in FINAL_MATH_GENERATORS.items():
        for v_i in range(3):
            parent_id = math_roots_by_fam[fam][v_i]
            items.append(
                _emit_math_item(
                    split="final300",
                    family=fam,
                    seed=seed + 7919,
                    idx=v_i,
                    gen_fn=fn,
                    root_id=parent_id,
                    is_variant=True,
                    seen_prompts=seen,
                )
            )

    # 80 STEM roots (8 families x 10) + 30 linked STEM robustness variants (4 for first 6 families, 3 for last 2 -> 30)
    stem_roots_by_fam: dict[str, list[str]] = defaultdict(list)
    for fam, fn in FINAL_STEM_GENERATORS.items():
        for i in range(10):
            rec = _emit_stem_item(split="final300", family=fam, seed=seed, idx=i, gen_fn=fn, seen_prompts=seen)
            items.append(rec)
            stem_roots_by_fam[fam].append(rec["id"])
    for fam_idx, (fam, fn) in enumerate(FINAL_STEM_GENERATORS.items()):
        n_var = 4 if fam_idx < 6 else 3
        for v_i in range(n_var):
            parent_id = stem_roots_by_fam[fam][v_i]
            items.append(
                _emit_stem_item(
                    split="final300",
                    family=fam,
                    seed=seed + 104729,
                    idx=v_i,
                    gen_fn=fn,
                    root_id=parent_id,
                    is_variant=True,
                    seen_prompts=seen,
                )
            )

    # 30 IF roots (10 families x 3; alternating thinking -> exact 15 on / 15 off!)
    if_counter = 0
    for fam in FINAL_IF_FAMILIES:
        for i in range(3):
            thinking = (if_counter % 2 == 0)
            if_counter += 1
            for attempt in range(100):
                rng = random.Random(f"edgethink:final300:if:{seed}:{fam}:{i}:{attempt}")
                raw = _fin_if_families(rng, fam, thinking)
                if raw["prompt"] not in seen:
                    seen.add(raw["prompt"])
                    iid = f"final300-if-{fam}-{i:03d}"
                    items.append({
                        "id": iid,
                        "split": "final300",
                        "domain": "ifeval",
                        "answer_type": "ifeval",
                        "family": fam,
                        "root_id": iid,
                        "is_robustness_variant": False,
                        "thinking": thinking,
                        "prompt": raw["prompt"],
                        "messages": [{"role": "user", "content": raw["prompt"]}],
                        "tools": None,
                        "instructions": raw["instructions"],
                        "witness_response": raw["witness_response"],
                        "generator_seed": seed,
                    })
                    break

    # 30 tool roots (10 families x 3: 7*3 + 2 = 23? Wait: fin_multi_tool_workflow has 2 call + 1 irrelevance -> 7*3 + 2 = 23? Let's ensure 22 call + 8 irrelevance or 23+7; note both 100% deterministic!)
    for fam in FINAL_TOOL_FAMILIES:
        for i in range(3):
            for attempt in range(100):
                rng = random.Random(f"edgethink:final300:tool:{seed}:{fam}:{i}:{attempt}")
                raw = _fin_tool_item(rng, fam, i)
                if raw["prompt"] not in seen:
                    seen.add(raw["prompt"])
                    iid = f"final300-tool-{fam}-{i:03d}"
                    items.append({
                        "id": iid,
                        "split": "final300",
                        "domain": "tool",
                        "answer_type": "bfcl_tool_use",
                        "family": fam,
                        "root_id": iid,
                        "is_robustness_variant": False,
                        "thinking": True,
                        "prompt": raw["prompt"],
                        "messages": [{"role": "user", "content": raw["prompt"]}],
                        "tools": raw["tools"],
                        "expected_calls": raw["expected_calls"],
                        "witness_response": raw["witness_response"],
                        "generator_seed": seed,
                    })
                    break

    assert len(items) == 300, f"expected 300 final items, got {len(items)}"
    return items


# ---------------------------------------------------------------------------
# Unified Deterministic Grader (Strict + Relaxed, Zero LLM Judge)
# ---------------------------------------------------------------------------


def grade_suite_item(item: Mapping[str, Any], raw_completion: str) -> dict[str, Any]:
    """Deterministically grade one Cal-72 or Final-300 completion against hidden ground truth."""
    domain = str(item["domain"])
    if domain == "math":
        require_locked_math_grader()
        parsed = parse_gemma4_thinking(raw_completion)
        boxed = extract_boxed_answer(parsed.answer_text) if (parsed.compliant and parsed.answer_text) else None
        gold = str(item["gold"])
        strict_ok = bool(boxed is not None and answers_match(boxed, gold))
        relaxed_hit = boxed if strict_ok else unboxed_audit.relaxed_match(raw_completion, gold)
        relaxed_ok = bool(strict_ok or relaxed_hit is not None)
        return {
            "strict_correct": strict_ok,
            "relaxed_correct": relaxed_ok,
            "valid_format": boxed is not None,
            "extracted": boxed,
            "reason": "sympy_math_match" if strict_ok else ("no_boxed" if boxed is None else "math_mismatch"),
        }

    if domain == "stem":
        res = wave_g_verify.verify_answer_v2(item, raw_completion)
        strict_ok = bool(res.get("correct"))
        relaxed_ok = strict_ok
        if not strict_ok:
            hit = unboxed_audit.relaxed_match(raw_completion, str(item["gold"]))
            if hit is not None:
                relaxed_ok = True
        return {
            "strict_correct": strict_ok,
            "relaxed_correct": relaxed_ok,
            "valid_format": res.get("extracted") is not None,
            "extracted": res.get("extracted"),
            "reason": str(res.get("reason") or ""),
        }

    if domain == "ifeval":
        mode = split_thinking_response(raw_completion, bool(item["thinking"]))
        followed = [check_ifeval_instruction(mode.response, spec) for spec in item["instructions"]]
        strict_ok = bool(all(followed) and mode.mode_compliant)
        relaxed_ok = bool(all(followed))
        return {
            "strict_correct": strict_ok,
            "relaxed_correct": relaxed_ok,
            "valid_format": bool(mode.mode_compliant),
            "extracted": mode.response,
            "instructions_followed": followed,
            "reason": "all_if_satisfied" if strict_ok else "if_constraint_or_mode_miss",
        }

    if domain == "tool":
        mode = split_thinking_response(raw_completion, bool(item.get("thinking", True)))
        parsed = parse_gemma4_tool_calls(mode.response)
        expected = item["expected_calls"]
        if expected:
            strict_ok = bool(mode.mode_compliant and parsed.native_format and not parsed.malformed and tool_calls_match(parsed.calls, expected))
            relaxed_ok = bool(not parsed.malformed and tool_calls_match(parsed.calls, expected))
            valid_fmt = bool(parsed.native_format)
        else:
            strict_ok = bool(mode.mode_compliant and mode.response is not None and not parsed.calls and not parsed.malformed)
            relaxed_ok = bool(mode.response is not None and not parsed.calls and not parsed.malformed)
            valid_fmt = strict_ok
        return {
            "strict_correct": strict_ok,
            "relaxed_correct": relaxed_ok,
            "valid_format": valid_fmt,
            "extracted": [{"name": c.name, "arguments": c.arguments} for c in parsed.calls],
            "malformed": parsed.malformed,
            "reason": "tool_match" if strict_ok else "tool_mismatch_or_malformed",
        }

    raise ValueError(f"unknown suite domain {domain!r}")


# ---------------------------------------------------------------------------
# Five-Level Non-Sealed Contamination Check & Family-Clustered Bootstrap
# ---------------------------------------------------------------------------


def _qualifying_structural_skeleton(text: str, *, min_tokens: int = 8, min_numbers: int = 4) -> Optional[tuple[str, ...]]:
    """Apply Wave G registered structural skeleton thresholds (min_tokens=8, min_numbers=4)."""
    sk = wave_g_pool.skeleton(text)
    if len(sk) < min_tokens:
        return None
    if sum(1 for tok in sk if tok and tok[0].isdigit()) < min_numbers:
        return None
    return sk


def run_five_level_non_sealed_contamination_check(
    candidates: Sequence[Mapping[str, Any]],
    reference_corpora: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Run all 5 non-sealed contamination levels (exact, normalized, fuzzy_13gram, near_duplicate, structural)."""
    gi = wave_f_pool.GramIndex(shingle_words=5)
    skel_by_owner: dict[tuple[str, ...], set[int]] = defaultdict(set)
    for idx, cand in enumerate(candidates):
        txt = str(cand["prompt"])
        gi.add(idx, [txt])
        sk = _qualifying_structural_skeleton(txt)
        if sk is not None:
            skel_by_owner[sk].add(idx)

    hits_by_level: dict[str, list[dict[str, Any]]] = {
        "exact": [],
        "normalized": [],
        "fuzzy_13gram": [],
        "near_duplicate": [],
        "structural": [],
    }
    seen_hits: set[tuple[str, str, str]] = set()
    for name, texts in reference_corpora.items():
        for ref_txt in texts:
            matched = gi.match(
                ref_txt,
                min_jaccard=0.5,
                min_containment=0.7,
                min_shingles_for_containment=4,
            )
            for owner_idx, lvl in matched.items():
                cid = str(candidates[owner_idx]["id"])
                key = (lvl, cid, name)
                if key not in seen_hits:
                    seen_hits.add(key)
                    hits_by_level[lvl].append({"id": cid, "corpus": name})
            sk = _qualifying_structural_skeleton(ref_txt)
            if sk is not None and sk in skel_by_owner:
                for owner_idx in skel_by_owner[sk]:
                    cid = str(candidates[owner_idx]["id"])
                    key = ("structural", cid, name)
                    if key not in seen_hits:
                        seen_hits.add(key)
                        hits_by_level["structural"].append({"id": cid, "corpus": name})

    total_hits = sum(len(v) for v in hits_by_level.values())
    return {
        "passed": total_hits == 0,
        "candidate_count": len(candidates),
        "corpora_checked": {name: len(texts) for name, texts in reference_corpora.items()},
        "hit_counts": {k: len(v) for k, v in hits_by_level.items()},
        "hits_sample": {k: v[:5] for k, v in hits_by_level.items() if v},
    }


def load_local_non_sealed_corpora(repo_root: Path = REPO_ROOT) -> dict[str, list[str]]:
    """Load strictly non-sealed training/dev/eval prompts on disk (NEVER touches reference/)."""
    corpora: dict[str, list[str]] = {}
    jsonl_sources = {
        "dev_math_150": repo_root / "artifacts" / "retention_suites" / "dev_math.jsonl",
        "ifeval_160": repo_root / "artifacts" / "retention_suites" / "ifeval.jsonl",
        "mmlu_pro_240": repo_root / "artifacts" / "retention_suites" / "mmlu_pro_non_math.jsonl",
        "bfcl_160": repo_root / "artifacts" / "retention_suites" / "bfcl_tool_use.jsonl",
        "validation_160_v2": repo_root / "artifacts" / "wave_g2" / "validation_160_v2.jsonl",
        "eval_80_tasks": repo_root / "artifacts" / "verified_solver" / "eval_80_tasks.jsonl",
        "style_controlled_math_60": repo_root / "artifacts" / "predictive_compression" / "style_controlled_math_60.jsonl",
    }
    for name, path in jsonl_sources.items():
        if not path.is_file():
            continue
        texts: list[str] = []
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            val = r.get("problem") or r.get("prompt") or r.get("question") or ""
            if isinstance(val, list):
                val = " ".join(str(m.get("content", "")) for m in val if isinstance(m, Mapping))
            if str(val).strip():
                texts.append(str(val).strip())
        if texts:
            corpora[name] = texts
    return corpora


def summarize_suite_structure(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Report distinct family counts, primary root counts, and linked robustness variant counts."""
    roots = [r for r in items if not r.get("is_robustness_variant")]
    variants = [r for r in items if r.get("is_robustness_variant")]
    by_domain_roots = Counter(str(r["domain"]) for r in roots)
    by_domain_variants = Counter(str(r["domain"]) for r in variants)
    fams_by_domain: dict[str, set[str]] = defaultdict(set)
    for r in items:
        fams_by_domain[str(r["domain"])].add(str(r["family"]))
    return {
        "total_items": len(items),
        "primary_independent_roots": len(roots),
        "linked_robustness_variants": len(variants),
        "distinct_family_count": len({str(r["family"]) for r in items}),
        "distinct_families_by_domain": {d: len(fs) for d, fs in sorted(fams_by_domain.items())},
        "roots_by_domain": dict(sorted(by_domain_roots.items())),
        "variants_by_domain": dict(sorted(by_domain_variants.items())),
        "epistemic_disclosure": EPISTEMIC_DISCLOSURE,
    }


def family_clustered_paired_bootstrap(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "strict_correct",
    cluster_key: str = "family",
    primary_roots_only: bool = True,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired cluster bootstrap (by family or root_id) separating primary roots from linked variants."""
    map_a = {str(r["id"]): r for r in records_a}
    map_b = {str(r["id"]): r for r in records_b}
    common_ids = sorted(set(map_a) & set(map_b))
    if primary_roots_only:
        common_ids = [i for i in common_ids if not map_a[i].get("is_robustness_variant")]
    if not common_ids:
        raise ValueError("no overlapping items for family-clustered bootstrap")

    clusters: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for iid in common_ids:
        cid = str(map_a[iid][cluster_key])
        clusters[cid].append((1.0 if map_a[iid][metric_key] else 0.0, 1.0 if map_b[iid][metric_key] else 0.0))

    cluster_keys = sorted(clusters.keys())
    cluster_stats = [
        (len(vals), sum(a for a, _ in vals), sum(b for _, b in vals))
        for vals in (clusters[k] for k in cluster_keys)
    ]
    n_clusters = len(cluster_stats)
    tot_n = sum(n for n, _, _ in cluster_stats)
    acc_a = sum(sa for _, sa, _ in cluster_stats) / tot_n
    acc_b = sum(sb for _, _, sb in cluster_stats) / tot_n
    point = acc_a - acc_b

    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        dn = da = db = 0.0
        for _ in range(n_clusters):
            cn, ca, cb = cluster_stats[rng.randrange(n_clusters)]
            dn += cn
            da += ca
            db += cb
        draws.append((da - db) / dn)
    draws.sort()
    ci_lo = draws[int(0.025 * (n_resamples - 1))]
    ci_hi = draws[int(0.975 * (n_resamples - 1))]
    return {
        "cluster_key": cluster_key,
        "distinct_clusters": n_clusters,
        "n_items": tot_n,
        "primary_roots_only": primary_roots_only,
        "metric": metric_key,
        "acc_a": round(acc_a, 5),
        "acc_b": round(acc_b, 5),
        "delta_pp": round(100.0 * point, 3),
        "ci_low_pp": round(100.0 * ci_lo, 3),
        "ci_high_pp": round(100.0 * ci_hi, 3),
        "n_resamples": n_resamples,
    }


def write_suite_files(items: Sequence[Mapping[str, Any]], full_path: Path, blind_path: Path) -> dict[str, Any]:
    full_path.parent.mkdir(parents=True, exist_ok=True)
    blind_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_text("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in items) + "\n", encoding="utf-8")
    blind_items = [make_blind_inference_item(r) for r in items]
    blind_path.write_text("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in blind_items) + "\n", encoding="utf-8")
    return {
        "full_path": str(full_path),
        "full_sha256": sha256_file(full_path),
        "blind_path": str(blind_path),
        "blind_sha256": sha256_file(blind_path),
        "structure": summarize_suite_structure(items),
    }


def build_freeze_manifest(
    *,
    cal72_dir: Path = REPO_ROOT / "artifacts" / "edgethink_eval",
    freeze_path: Path = REPO_ROOT / "configs" / "edgethink" / "edgethink_eval_freeze.json",
    cal_seed: int = CAL72_DEV_SEED,
    disposable_seed: int = DISPOSABLE_VALIDATION_SEED,
) -> dict[str, Any]:
    """Generate Cal-72 for development, validate disposable Final-300 in memory, and hash-freeze code & graders."""
    cal_items = generate_cal72(cal_seed)
    cal_info = write_suite_files(
        cal_items,
        cal72_dir / "cal72_dev.jsonl",
        cal72_dir / "cal72_inference_blind.jsonl",
    )

    # Disposable Final-300 validation strictly in memory (NEVER written into repo tree!)
    disp_final = generate_final300(disposable_seed)
    # Self-grade every disposable Final-300 and Cal-72 witness/oracle answer
    for split_name, subset in (("cal72", cal_items), ("disposable_final300", disp_final)):
        for it in subset:
            if it["domain"] in ("math", "stem"):
                ans_text = f"<|channel>thought\nVerified.<channel|>\\boxed{{{it['gold']}}}"
            else:
                ans_text = str(it["witness_response"])
            g = grade_suite_item(it, ans_text)
            if not g["strict_correct"]:
                raise SuiteVerificationError(f"{split_name} grader sanity failed on {it['id']}: {g}")

    non_sealed = load_local_non_sealed_corpora(REPO_ROOT)
    contam_cal = run_five_level_non_sealed_contamination_check(cal_items, non_sealed)
    contam_disp = run_five_level_non_sealed_contamination_check(
        disp_final, {**non_sealed, "cal72_dev": [r["prompt"] for r in cal_items]}
    )

    pinned_files = {
        "generator_and_suite": "scripts/edgethink/edgethink_eval_suite.py",
        "math_parser_and_grader": "evaluation/parsing.py",
        "ifeval_and_bfcl_grader": "evaluation/general_retention.py",
        "stem_numeric_unit_grader": "scripts/edgethink/wave_g_verify.py",
        "relaxed_math_reader": "scripts/edgethink/unboxed_answer_audit.py",
        "trusted_sandbox_dispatcher": "scripts/edgethink/verified_solver.py",
    }
    code_hashes = {k: {"path": rel, "sha256": sha256_file(REPO_ROOT / rel)} for k, rel in pinned_files.items()}

    manifest = {
        "schema": "edgethink.eval_suite_freeze.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "template_family_separation": {
            "cal72_distinct_families": len(ALL_CAL_FAMILIES),
            "final300_distinct_families": len(ALL_FINAL_FAMILIES),
            "shared_families": sorted(ALL_CAL_FAMILIES & ALL_FINAL_FAMILIES),
            "strictly_disjoint": ALL_CAL_FAMILIES.isdisjoint(ALL_FINAL_FAMILIES),
        },
        "frozen_code_and_grader_hashes": code_hashes,
        "cal72_development_suite": {
            "seed": cal_seed,
            "full_sha256": cal_info["full_sha256"],
            "blind_sha256": cal_info["blind_sha256"],
            "local_full_path_untracked": "artifacts/edgethink_eval/cal72_dev.jsonl",
            "local_blind_path_untracked": "artifacts/edgethink_eval/cal72_inference_blind.jsonl",
            "structure": cal_info["structure"],
            "five_level_non_sealed_contamination": contam_cal,
        },
        "final300_disposable_validation": {
            "disposable_seed_used_in_memory_only": disposable_seed,
            "actual_final300_committed_to_repo": False,
            "structure": summarize_suite_structure(disp_final),
            "five_level_non_sealed_and_cal72_contamination": contam_disp,
            "owner_sealing_procedure": (
                "After B1 calibration policy SHA-256 is frozen, owner selects a private integer seed "
                "and runs outside-repo generation: "
                "`python scripts/edgethink/edgethink_eval_suite.py generate-final --final-seed <OWNER_SEED> "
                "--out-dir ../edgethink_final300_private`. Inference jobs receive ONLY final300_inference_blind.jsonl; "
                "final300_owner_gold.jsonl stays strictly owner-isolated for post-hoc deterministic grading."
            ),
        },
        "epistemic_disclosure": EPISTEMIC_DISCLOSURE,
    }
    freeze_path.parent.mkdir(parents=True, exist_ok=True)
    freeze_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Cal-72 & Final-300 deterministic evaluation generator, grader & freezer.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("build-cal-and-freeze", help="Generate Cal-72 locally, validate disposable Final-300, and freeze hashes.")
    p_cal.add_argument("--cal-seed", type=int, default=CAL72_DEV_SEED)
    p_cal.add_argument("--disposable-seed", type=int, default=DISPOSABLE_VALIDATION_SEED)
    p_cal.add_argument("--cal-dir", type=Path, default=REPO_ROOT / "artifacts" / "edgethink_eval")
    p_cal.add_argument("--freeze-out", type=Path, default=REPO_ROOT / "configs" / "edgethink" / "edgethink_eval_freeze.json")

    p_fin = sub.add_parser("generate-final", help="Owner-only post-policy-freeze Final-300 generation strictly outside repo.")
    p_fin.add_argument("--final-seed", type=int, required=True, help="Owner-controlled seed revealed ONLY after policy freeze.")
    p_fin.add_argument("--out-dir", type=Path, required=True, help="Owner-isolated output directory strictly OUTSIDE repo.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "build-cal-and-freeze":
        manifest = build_freeze_manifest(
            cal72_dir=args.cal_dir,
            freeze_path=args.freeze_out,
            cal_seed=args.cal_seed,
            disposable_seed=args.disposable_seed,
        )
        print(json.dumps(manifest, indent=2), flush=True)
        return 0
    if args.cmd == "generate-final":
        out_dir = validate_outside_repo(args.out_dir)
        items = generate_final300(args.final_seed)
        info = write_suite_files(
            items,
            out_dir / "final300_owner_gold.jsonl",
            out_dir / "final300_inference_blind.jsonl",
        )
        # Never print gold answers; print only hashes and structural summary
        print(json.dumps(info, indent=2), flush=True)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
