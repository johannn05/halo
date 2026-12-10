"""Programmatically generated math problems with exact answers, for held-out verification.

    python -m evaluation.fresh_math_generator --seed 7 --count 120 --out fresh.jsonl
    python -m evaluation.fresh_math_generator --seed 7 --count 120 --only held-out \
        --held-out-families crt_congruence,modular_recurrence --out fresh_held_out.jsonl

Every problem is drawn from a parameterized family, and its answer is computed, never written by a model. Each
family has two independent routes to the answer: a closed-form or structured **solver**, and a **verifier** that
gets there another way (exhaustive search, direct summation, a counting theorem). A problem is emitted only when
the two agree; a disagreement raises.

==============================  =======================================  =====================================
family                          solver                                   verifier
==============================  =======================================  =====================================
``crt_congruence``              Chinese Remainder Theorem                search over one full period
``constrained_combinatorics``   inclusion-exclusion over forbidden       dynamic programming over the grid
                                points, or over capped variables         or enumeration
``exact_finite_series``         closed form                              term-by-term exact summation
``bounded_diophantine``         extended Euclid and interval arithmetic  enumeration
``analytic_geometry``           shoelace formula, or interval counting   Pick's theorem, or enumeration
``modular_recurrence``          matrix exponentiation                    simulation with cycle detection
==============================  =======================================  =====================================

Problems are a pure function of ``(seed, family, index)``: the same arguments give the same file on any machine.
Records are ``{"id", "family", "prompt", "answer", "verification_proof_meta", "seed", "split"}``; answers are
integers or reduced fractions ``p/q`` as strings.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from fractions import Fraction
from itertools import combinations
from math import comb, gcd, isqrt, prod
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

FRESH_MATH_FAMILIES = (
    "crt_congruence",
    "constrained_combinatorics",
    "exact_finite_series",
    "bounded_diophantine",
    "analytic_geometry",
    "modular_recurrence",
)
INTEGER_ANSWER = "Give the answer as an integer."
FRACTION_ANSWER = "Give the answer as a fraction in lowest terms."


class FreshMathVerificationError(AssertionError):
    """The solver and the independent verifier of a generated problem disagree."""


def format_answer(value: Any) -> str:
    """An integer, or a reduced fraction ``p/q``."""
    value = Fraction(value)
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


# ---------------------------------------------------------------------------
# 1. Chinese Remainder Theorem
# ---------------------------------------------------------------------------

_CRT_MODULI = (3, 4, 5, 7, 8, 9, 11, 13, 17, 19, 23, 25)


def solve_crt(residues: Sequence[int], moduli: Sequence[int]) -> tuple[int, int]:
    """``(x, M)``: the solution in ``[0, M)`` of ``x = r_i (mod m_i)`` for pairwise coprime moduli."""
    x, period = 0, 1
    for residue, modulus in zip(residues, moduli):
        step = ((residue - x) * pow(period, -1, modulus)) % modulus
        x += period * step
        period *= modulus
    return x % period, period


def _crt(rng: random.Random) -> dict[str, Any]:
    while True:
        moduli = sorted(rng.sample(_CRT_MODULI, 3))
        if all(gcd(a, b) == 1 for a, b in combinations(moduli, 2)):
            break
    residues = [rng.randrange(m) for m in moduli]
    if not any(residues):
        residues[0] = 1
    # The verifier searches one full period, which it takes from the moduli, not from the solver.
    period = prod(moduli)
    base, solver_period = solve_crt(residues, moduli)
    if solver_period != period or not 0 <= base < period:
        raise FreshMathVerificationError(
            f"crt_congruence: the solver reports period {solver_period} and residue {base} for moduli {moduli}"
        )
    clauses = ", ".join(f"a remainder of {r} when divided by {m}" for r, m in zip(residues, moduli))
    variant = rng.choice(("smallest", "largest_below", "count"))
    matches = lambda n: all(n % m == r for r, m in zip(residues, moduli))  # noqa: E731
    if variant == "smallest":
        answer = base if base > 0 else period
        check = next(n for n in range(1, period + 1) if matches(n))
        question = f"What is the smallest positive integer that leaves {clauses}?"
        bound = None
    elif variant == "largest_below":
        bound = period * rng.randint(2, 5) + rng.randrange(period)
        answer = base + period * ((bound - 1 - base) // period)
        check = next(n for n in range(bound - 1, bound - 1 - period, -1) if matches(n))
        question = f"What is the largest integer less than {bound} that leaves {clauses}?"
    else:
        bound = period * rng.randint(2, 6) + rng.randrange(period)
        answer = (bound - base) // period + (1 if base > 0 else 0) if bound >= base else 0
        check = sum(1 for n in range(1, bound + 1) if matches(n))
        question = f"How many integers n with 1 <= n <= {bound} leave {clauses}?"
    return {
        "prompt": f"{question} {INTEGER_ANSWER}",
        "solver_answer": answer,
        "verifier_answer": check,
        "solver": "chinese_remainder_theorem",
        "verifier": "exhaustive_search_over_one_period",
        "parameters": {"variant": variant, "moduli": moduli, "residues": residues, "bound": bound},
    }


# ---------------------------------------------------------------------------
# 2. Constrained combinatorics
# ---------------------------------------------------------------------------


def _monotone_paths(start: tuple[int, int], end: tuple[int, int]) -> int:
    dx, dy = end[0] - start[0], end[1] - start[1]
    return comb(dx + dy, dx) if dx >= 0 and dy >= 0 else 0


def count_paths_avoiding(width: int, height: int, forbidden: Sequence[tuple[int, int]]) -> int:
    """Monotone lattice paths from (0, 0) to (width, height) through no forbidden point, by inclusion-exclusion."""
    total = 0
    points = sorted(forbidden)
    for size in range(len(points) + 1):
        for subset in combinations(points, size):
            chain = [(0, 0), *subset, (width, height)]
            ways = 1
            for a, b in zip(chain, chain[1:]):
                ways *= _monotone_paths(a, b)
            total += (-1) ** size * ways
    return total


def _paths_by_dp(width: int, height: int, forbidden: Sequence[tuple[int, int]]) -> int:
    blocked = set(forbidden)
    ways = [[0] * (height + 1) for _ in range(width + 1)]
    ways[0][0] = 1
    for x in range(width + 1):
        for y in range(height + 1):
            if (x, y) in blocked:
                ways[x][y] = 0
            elif (x, y) != (0, 0):
                ways[x][y] = (ways[x - 1][y] if x else 0) + (ways[x][y - 1] if y else 0)
    return ways[width][height]


def count_capped_compositions(total: int, caps: Sequence[int]) -> int:
    """Non-negative solutions of ``x_1 + ... + x_k = total`` with ``x_i <= caps[i]``, by inclusion-exclusion."""
    k, count = len(caps), 0
    for size in range(k + 1):
        for subset in combinations(range(k), size):
            rest = total - sum(caps[i] + 1 for i in subset)
            if rest >= 0:
                count += (-1) ** size * comb(rest + k - 1, k - 1)
    return count


def _combinatorics(rng: random.Random) -> dict[str, Any]:
    if rng.random() < 0.6:
        width, height = rng.randint(4, 8), rng.randint(4, 8)
        ends = ((0, 0), (width, height))
        cells = [(x, y) for x in range(width + 1) for y in range(height + 1) if (x, y) not in ends]
        forbidden = sorted(rng.sample(cells, rng.randint(1, 3)))
        listed = ", ".join(f"({x}, {y})" for x, y in forbidden)
        noun = "the point" if len(forbidden) == 1 else "any of the points"
        prompt = (
            f"A path on the integer lattice starts at (0, 0) and ends at ({width}, {height}); each step moves one "
            f"unit right or one unit up. How many such paths do not pass through {noun} {listed}? {INTEGER_ANSWER}"
        )
        return {
            "prompt": prompt,
            "solver_answer": count_paths_avoiding(width, height, forbidden),
            "verifier_answer": _paths_by_dp(width, height, forbidden),
            "solver": "inclusion_exclusion_over_forbidden_points",
            "verifier": "grid_dynamic_programming",
            "parameters": {"variant": "lattice_paths", "width": width, "height": height, "forbidden": forbidden},
        }
    caps = [rng.randint(5, 25) for _ in range(3)]
    total = rng.randint(max(caps), sum(caps) - 3)
    brute = sum(
        1 for x in range(caps[0] + 1) for y in range(caps[1] + 1) if 0 <= total - x - y <= caps[2]
    )
    prompt = (
        f"How many ordered triples (x, y, z) of non-negative integers satisfy x + y + z = {total} with "
        f"x <= {caps[0]}, y <= {caps[1]} and z <= {caps[2]}? {INTEGER_ANSWER}"
    )
    return {
        "prompt": prompt,
        "solver_answer": count_capped_compositions(total, caps),
        "verifier_answer": brute,
        "solver": "inclusion_exclusion_over_capped_variables",
        "verifier": "enumeration",
        "parameters": {"variant": "capped_compositions", "total": total, "caps": caps},
    }


# ---------------------------------------------------------------------------
# 3. Exact finite series
# ---------------------------------------------------------------------------


def _series(rng: random.Random) -> dict[str, Any]:
    if rng.random() < 0.5:
        a, b, n = rng.randint(1, 5), rng.randint(0, 6), rng.randint(5, 60)
        closed = Fraction(1, a) * (Fraction(1, a + b) - Fraction(1, a * (n + 1) + b))
        direct = sum(Fraction(1, (a * k + b) * (a * (k + 1) + b)) for k in range(1, n + 1))
        first = f"{a}k + {b}" if b else f"{a}k"
        second = f"{a}k + {a + b}"
        prompt = (
            f"Evaluate the sum of 1 / (({first})({second})) over the integers k from 1 to {n}. {FRACTION_ANSWER}"
        )
        return {
            "prompt": prompt,
            "solver_answer": closed,
            "verifier_answer": direct,
            "solver": "telescoping_closed_form",
            "verifier": "term_by_term_exact_summation",
            "parameters": {"variant": "telescoping", "a": a, "b": b, "n": n},
        }
    r, n = rng.choice((2, 3, -2, -3)), rng.randint(5, 30)
    numerator = r * (1 - (n + 1) * r**n + n * r ** (n + 1))
    closed = Fraction(numerator, (1 - r) ** 2)
    direct = sum(k * r**k for k in range(1, n + 1))
    base = f"({r})" if r < 0 else str(r)
    prompt = f"Evaluate the sum of k * {base}^k over the integers k from 1 to {n}. {INTEGER_ANSWER}"
    return {
        "prompt": prompt,
        "solver_answer": closed,
        "verifier_answer": direct,
        "solver": "arithmetic_geometric_closed_form",
        "verifier": "term_by_term_exact_summation",
        "parameters": {"variant": "arithmetic_geometric", "r": r, "n": n},
    }


# ---------------------------------------------------------------------------
# 4. Bounded Diophantine counting
# ---------------------------------------------------------------------------


def _extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    if b == 0:
        return a, 1, 0
    g, x, y = _extended_gcd(b, a % b)
    return g, y, x - (a // b) * y


def _ceil_div(a: int, b: int) -> int:
    return -((-a) // b)


def count_bounded_linear_solutions(a: int, b: int, c: int, x_max: int, y_max: int) -> int:
    """Integer solutions of ``a x + b y = c`` with ``0 <= x <= x_max`` and ``0 <= y <= y_max`` (``a, b > 0``)."""
    g, u, v = _extended_gcd(a, b)
    if c % g:
        return 0
    x0, y0 = u * (c // g), v * (c // g)
    step_x, step_y = b // g, a // g  # x = x0 + step_x t, y = y0 - step_y t
    low = max(_ceil_div(-x0, step_x), _ceil_div(y0 - y_max, step_y))
    high = min((x_max - x0) // step_x, y0 // step_y)
    return max(0, high - low + 1)


def _diophantine(rng: random.Random) -> dict[str, Any]:
    a, b = rng.randint(2, 15), rng.randint(2, 15)
    x_max, y_max = rng.randint(20, 200), rng.randint(20, 200)
    c = a * rng.randint(0, x_max) + b * rng.randint(0, y_max)
    brute = sum(1 for x in range(x_max + 1) if (c - a * x) % b == 0 and 0 <= (c - a * x) // b <= y_max)
    prompt = (
        f"How many pairs of integers (x, y) satisfy {a}x + {b}y = {c} with 0 <= x <= {x_max} and "
        f"0 <= y <= {y_max}? {INTEGER_ANSWER}"
    )
    return {
        "prompt": prompt,
        "solver_answer": count_bounded_linear_solutions(a, b, c, x_max, y_max),
        "verifier_answer": brute,
        "solver": "extended_euclid_and_interval_arithmetic",
        "verifier": "enumeration",
        "parameters": {"a": a, "b": b, "c": c, "x_max": x_max, "y_max": y_max},
    }


# ---------------------------------------------------------------------------
# 5. Analytic geometry
# ---------------------------------------------------------------------------


def shoelace_area(vertices: Sequence[tuple[int, int]]) -> Fraction:
    twice = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(vertices, [*vertices[1:], vertices[0]]))
    return Fraction(abs(twice), 2)


def _on_segment(p: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> bool:
    cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    return cross == 0 and min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def _strictly_inside(p: tuple[int, int], vertices: Sequence[tuple[int, int]]) -> bool:
    inside = False
    for a, b in zip(vertices, [*vertices[1:], vertices[0]]):
        if _on_segment(p, a, b):
            return False
        if (a[1] > p[1]) != (b[1] > p[1]):
            side = (b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1])
            if (side > 0) == (b[1] > a[1]):
                inside = not inside
    return inside


def area_by_pick(vertices: Sequence[tuple[int, int]]) -> Fraction:
    """Pick's theorem, with the interior and boundary lattice points counted one by one."""
    edges = list(zip(vertices, [*vertices[1:], vertices[0]]))
    boundary = sum(gcd(abs(b[0] - a[0]), abs(b[1] - a[1])) for a, b in edges)
    xs, ys = [v[0] for v in vertices], [v[1] for v in vertices]
    interior = sum(
        1
        for x in range(min(xs), max(xs) + 1)
        for y in range(min(ys), max(ys) + 1)
        if _strictly_inside((x, y), vertices)
    )
    return Fraction(interior) + Fraction(boundary, 2) - 1


def count_disc_half_plane_points(radius: int, a: int, b: int, c: int) -> int:
    """Lattice points with ``x^2 + y^2 <= radius^2`` and ``a x + b y >= c``, one column of the disc at a time."""
    count = 0
    for x in range(-radius, radius + 1):
        top = isqrt(radius * radius - x * x)
        low, high = -top, top
        rest = c - a * x  # b y >= rest
        if b > 0:
            low = max(low, _ceil_div(rest, b))
        elif b < 0:
            high = min(high, rest // b)
        elif rest > 0:
            continue
        count += max(0, high - low + 1)
    return count


def linear_form(a: int, b: int) -> str:
    """``a x + b y`` as it is written by hand: no zero term, no coefficient 1, a minus sign instead of ``+ -``."""

    def term(coefficient: int, name: str) -> str:
        magnitude = "" if abs(coefficient) == 1 else str(abs(coefficient))
        return f"{magnitude}{name}"

    if a == 0 and b == 0:
        raise ValueError("a linear form needs a non-zero coefficient")
    if a == 0:
        return ("-" if b < 0 else "") + term(b, "y")
    text = ("-" if a < 0 else "") + term(a, "x")
    if b:
        text += (" - " if b < 0 else " + ") + term(b, "y")
    return text


def _geometry(rng: random.Random) -> dict[str, Any]:
    if rng.random() < 0.5:
        # One vertex in each open quadrant, taken counter-clockwise: star-shaped about the origin, hence simple.
        signs = ((1, 1), (-1, 1), (-1, -1), (1, -1))
        vertices = [(sx * rng.randint(1, 9), sy * rng.randint(1, 9)) for sx, sy in signs]
        listed = ", ".join(f"({x}, {y})" for x, y in vertices)
        prompt = (
            f"A quadrilateral has vertices {listed}, joined in that order. What is its area? "
            "Give the answer as an integer or as a fraction in lowest terms."
        )
        return {
            "prompt": prompt,
            "solver_answer": shoelace_area(vertices),
            "verifier_answer": area_by_pick(vertices),
            "solver": "shoelace_formula",
            "verifier": "picks_theorem_with_counted_lattice_points",
            "parameters": {"variant": "polygon_area", "vertices": vertices},
        }
    radius = rng.randint(4, 12)
    a, b = rng.randint(-3, 3), rng.randint(-3, 3)
    if a == 0 and b == 0:
        a = 1
    c = rng.randint(-5, 5)
    brute = sum(
        1
        for x in range(-radius, radius + 1)
        for y in range(-radius, radius + 1)
        if x * x + y * y <= radius * radius and a * x + b * y >= c
    )
    prompt = (
        f"How many points (x, y) with integer coordinates satisfy both x^2 + y^2 <= {radius * radius} and "
        f"{linear_form(a, b)} >= {c}? {INTEGER_ANSWER}"
    )
    return {
        "prompt": prompt,
        "solver_answer": count_disc_half_plane_points(radius, a, b, c),
        "verifier_answer": brute,
        "solver": "column_interval_counting",
        "verifier": "enumeration",
        "parameters": {"variant": "disc_half_plane", "radius": radius, "a": a, "b": b, "c": c},
    }


# ---------------------------------------------------------------------------
# 6. Linear recurrences modulo m
# ---------------------------------------------------------------------------


def linear_recurrence_term(a0: int, a1: int, p: int, q: int, n: int, modulus: int) -> int:
    """``a_n mod modulus`` for ``a_k = p a_{k-1} + q a_{k-2}``, by exponentiating the companion matrix."""

    def multiply(left: Sequence[int], right: Sequence[int]) -> tuple[int, int, int, int]:
        return (
            (left[0] * right[0] + left[1] * right[2]) % modulus,
            (left[0] * right[1] + left[1] * right[3]) % modulus,
            (left[2] * right[0] + left[3] * right[2]) % modulus,
            (left[2] * right[1] + left[3] * right[3]) % modulus,
        )

    result, base, power = (1, 0, 0, 1), (p % modulus, q % modulus, 1, 0), n
    while power:
        if power & 1:
            result = multiply(result, base)
        base = multiply(base, base)
        power >>= 1
    # (a_{n+1}, a_n) = M^n (a_1, a_0)
    return (result[2] * a1 + result[3] * a0) % modulus


def _recurrence_by_cycle(a0: int, a1: int, p: int, q: int, n: int, modulus: int) -> int:
    """Simulate until a state ``(a_k, a_{k+1})`` repeats, then index into the cycle. Handles a pre-periodic tail."""
    seen: dict[tuple[int, int], int] = {}
    terms = []
    state = (a0 % modulus, a1 % modulus)
    while state not in seen:
        seen[state] = len(terms)
        terms.append(state[0])
        state = (state[1], (p * state[1] + q * state[0]) % modulus)
    tail, period = seen[state], len(terms) - seen[state]
    return terms[n] if n < len(terms) else terms[tail + (n - tail) % period]


def _recurrence(rng: random.Random) -> dict[str, Any]:
    modulus = rng.randint(7, 97)
    p, q = rng.randint(1, modulus - 1), rng.randint(1, modulus - 1)
    a0, a1 = rng.randrange(modulus), rng.randrange(modulus)
    n = rng.randint(10**4, 10**15)
    prompt = (
        f"A sequence is defined by a_0 = {a0}, a_1 = {a1} and a_n = {p} * a_(n-1) + {q} * a_(n-2) for n >= 2. "
        f"What is the remainder when a_{n} is divided by {modulus}? {INTEGER_ANSWER}"
    )
    return {
        "prompt": prompt,
        "solver_answer": linear_recurrence_term(a0, a1, p, q, n, modulus),
        "verifier_answer": _recurrence_by_cycle(a0, a1, p, q, n, modulus),
        "solver": "companion_matrix_exponentiation",
        "verifier": "simulation_with_cycle_detection",
        "parameters": {"a0": a0, "a1": a1, "p": p, "q": q, "n": n, "modulus": modulus},
    }


_GENERATORS: dict[str, Callable[[random.Random], dict[str, Any]]] = {
    "crt_congruence": _crt,
    "constrained_combinatorics": _combinatorics,
    "exact_finite_series": _series,
    "bounded_diophantine": _diophantine,
    "analytic_geometry": _geometry,
    "modular_recurrence": _recurrence,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_problem(family: str, seed: int, index: int, attempt: int = 0) -> dict[str, Any]:
    """One verified problem. Raises :class:`FreshMathVerificationError` if solver and verifier disagree."""
    if family not in _GENERATORS:
        raise ValueError(f"unknown family {family!r}; known: {list(FRESH_MATH_FAMILIES)}")
    draft = _GENERATORS[family](random.Random(f"fresh-math:{seed}:{family}:{index}:{attempt}"))
    solved, checked = Fraction(draft["solver_answer"]), Fraction(draft["verifier_answer"])
    if solved != checked:
        raise FreshMathVerificationError(
            f"{family} #{index} (seed {seed}): solver {draft['solver']} gives {solved}, "
            f"verifier {draft['verifier']} gives {checked}; parameters {draft['parameters']}"
        )
    return {
        "id": f"fresh-{family}-{seed}-{index}",
        "family": family,
        "prompt": draft["prompt"],
        "answer": format_answer(solved),
        "verification_proof_meta": {
            "solver": draft["solver"],
            "verifier": draft["verifier"],
            "solver_answer": format_answer(solved),
            "verifier_answer": format_answer(checked),
            "verified": True,
            "parameters": draft["parameters"],
            "attempt": attempt,
        },
        "seed": seed,
    }


def generate_fresh_problems(
    count: int,
    seed: int,
    *,
    families: Sequence[str] = FRESH_MATH_FAMILIES,
    held_out_families: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """``count`` verified problems, spread evenly over ``families``, with distinct prompts.

    A problem whose family is in ``held_out_families`` is marked ``"split": "held_out"``; the others ``"seen"``.
    Train on the seen families and evaluate on the held-out ones to test transfer to an unseen structure.
    """
    families = tuple(families)
    unknown = [name for name in (*families, *held_out_families) if name not in _GENERATORS]
    if unknown or not families or len(set(families)) != len(families):
        raise ValueError(
            f"families must be distinct names from {list(FRESH_MATH_FAMILIES)}; got {unknown or families}"
        )
    if count < 0:
        raise ValueError("count must be non-negative")
    held_out = set(held_out_families)
    problems, prompts = [], set()
    share, extra = divmod(count, len(families))
    per_family = {name: share + (1 if position < extra else 0) for position, name in enumerate(families)}
    for index in range(max(per_family.values(), default=0)):
        for family in families:
            if index >= per_family[family]:
                continue
            for attempt in range(1000):
                problem = generate_problem(family, seed, index, attempt)
                if problem["prompt"] not in prompts:
                    break
            else:
                raise RuntimeError(f"{family}: no new problem after 1000 attempts; the family is exhausted")
            prompts.add(problem["prompt"])
            problem["split"] = "held_out" if family in held_out else "seen"
            problems.append(problem)
    return problems


def dedup_against_reference(
    problems: Sequence[Mapping[str, Any]], reference: Mapping[str, Sequence[str]]
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """Remove generated problems that match a reference prompt (exact, normalized or 13-gram), e.g. ``train_math``.

    Only a match with a reference set removes a problem. Problems of one family share their template, hence long
    runs of words, with each other; that is not a leak and they are kept.
    """
    from data.dedup import deduplicate_against_sealed  # noqa: PLC0415 - the generator itself needs no data package

    _, report = deduplicate_against_sealed(list(problems), dict(reference))
    leaked = {entry["index"]: entry["matched"] for entry in report["removed"] if entry["matched"] != "internal"}
    kept = [problem for index, problem in enumerate(problems) if index not in leaked]
    summary = {
        "num_candidates": len(problems),
        "num_removed": len(leaked),
        "num_kept": len(kept),
        "removed_ids": [problems[index]["id"] for index in sorted(leaked)],
        "matched": {name: sum(1 for source in leaked.values() if source == name) for name in reference},
        "procedure": report["procedure"],
    }
    return kept, summary


def _read_prompts(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as handle:
        return [str(json.loads(line)["prompt"]) for line in handle if line.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--families", default=",".join(FRESH_MATH_FAMILIES))
    parser.add_argument("--held-out-families", default="", help="comma-separated families marked held_out")
    parser.add_argument("--only", choices=("all", "held-out", "seen"), default="all")
    parser.add_argument("--train-math", type=Path, default=None, help="JSONL with a prompt field, to dedup against")
    parser.add_argument("--dev-math", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    held_out = [name for name in args.held_out_families.split(",") if name]
    problems = generate_fresh_problems(
        args.count, args.seed, families=[n for n in args.families.split(",") if n], held_out_families=held_out
    )
    named = (("train_math", args.train_math), ("dev_math", args.dev_math))
    reference = {name: _read_prompts(path) for name, path in named if path}
    removed = 0
    if reference:
        kept, report = dedup_against_reference(problems, reference)
        removed, problems = report["num_removed"], list(kept)
    wanted = {"all": None, "held-out": "held_out", "seen": "seen"}[args.only]
    problems = [p for p in problems if wanted is None or p["split"] == wanted]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        for problem in problems:
            handle.write(json.dumps(problem, sort_keys=True) + "\n")
    print(f"wrote {len(problems)} verified problems to {args.out} ({removed} removed by deduplication)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
