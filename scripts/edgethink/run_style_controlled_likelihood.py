"""Wave 2 Item C (HELD PENDING G0): Style-Controlled Predictive Likelihood Suite.

Evaluates up to 7 checkpoints (Stock BF16, Google Official W4 QAT, Trained W4-4,
H3-Affine-4, H3-QAT-4, G1 v4 step-75, and conditional G0 step-75 — or 6 checkpoints
with ``--skip-g0`` if G0 is unavailable) on an independently authored 60-problem
mathematical corpus (plus 20 paired equivalent concise style-B solutions).

Measures three strictly separated conditional NLL / bits-per-token targets:
  1. ``full_solution``: full worked solution after ``<|turn>model\\n`` through ``<turn|>``.
  2. ``equation_tokens``: tokens spanning mathematical equations (expressions with ``=``).
  3. ``final_answer_tokens``: tokens strictly inside the final ``\\boxed{...}`` answer.

Runs ``verify_prompt_logprobs_canary`` on EVERY checkpoint (including every packed model)
and reports numerical prefix-vs-prompt error in comparable nats and bits/token units.
Timeout is hard-capped at 17 minutes on ``rtx-pro-6000`` ($0.7792 <= $0.78 cap).

Do NOT launch on GPU while G0 remains pending unless the owner explicitly authorizes
either post-G0 7-model execution or ``--skip-g0`` 6-model execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import predictive_compression as pc  # noqa: E402
import run_predictive_compression as p02  # noqa: E402
from evaluation.gemma4_tokenizer import LocalGemma4Tokenizer  # noqa: E402
from evaluation.parsing import extract_boxed_answer  # noqa: E402

FLAVOR = "rtx-pro-6000"
TIMEOUT_MINUTES = 17  # 17/60 * $2.75 = $0.7792 <= $0.78 cap
CAP_DOLLARS = 0.78
REMOTE_ROOT = "predictive_compression_w2_style"
WORK = "/tmp/w2_style_likelihood"
DEFAULT_CORPUS = REPO_ROOT / "artifacts" / "predictive_compression" / "style_controlled_math_60.jsonl"
TEMPLATE_PATH = REPO_ROOT / "configs" / "edgethink" / "gemma4_edgethink_train.jinja"
ASSISTANT_HEADER = "<|turn>model\n"
TURN_END = "<turn|>"

_EQ_SPAN_RE = re.compile(r"\$[^$\n]*=[^$\n]*\$")
_BOXED_RE = re.compile(r"\\boxed\{")


def _build_60_independent_math_items() -> list[dict[str, Any]]:
    """Deterministically generate 60 independently authored, exact-arithmetic math items (10 x 6 domains).

    Every problem and solution is generated directly from closed-form mathematical templates
    with unique parameters, avoiding any reuse of benchmark datasets (DeepScaleR, dev_math,
    MATH-500, AIME, OpenR1, or NuminaMath). Twenty items (indices 0, 1, 2, 3 in the first
    two domains and 0, 1, 2 in the remaining four) include two equivalent concise styles:
      - ``style_a``: compact prose + algebraic equations
      - ``style_b``: terse numbered steps
    """
    items: list[dict[str, Any]] = []

    # 1. Algebra / Linear & Quadratic Systems (10 items)
    alg_params = [
        (3, 5, 19, 2, -1, 4),      # x=3, y=2 -> 3*3+5*2=19, 2*3-2=4
        (4, 3, 25, 1, 2, 10),      # x=4, y=3
        (5, -2, 11, 3, 4, 27),     # x=3, y=2? wait solve directly below!
        (2, 7, 31, 5, -3, 16),
        (6, 1, 29, 2, 5, 29),
        (7, -4, 17, 3, 2, 29),
        (3, 4, 34, 5, -2, 14),
        (8, 3, 43, 2, -5, -1),
        (5, 6, 47, 4, -3, 11),
        (9, -2, 31, 1, 4, 29),
    ]
    for idx, (a, b, _, c, d, _) in enumerate(alg_params):
        # Pick exact integer solutions (x0, y0)
        x0 = 3 + (idx % 5)
        y0 = 2 + ((idx * 2 + 1) % 5)
        e1 = a * x0 + b * y0
        e2 = c * x0 + d * y0
        det = a * d - b * c
        assert det != 0
        ans = x0 + y0
        prob = (
            f"Solve the linear system ${a}x {'+' if b >= 0 else '-'} {abs(b)}y = {e1}$ and "
            f"${c}x {'+' if d >= 0 else '-'} {abs(d)}y = {e2}$ for real numbers $x$ and $y$. "
            f"Compute $x + y$."
        )
        sol_a = (
            f"By Cramer's rule, the determinant is $\\Delta = ({a})({d}) - ({b})({c}) = {det}$. "
            f"Thus $x = ({e1} \\cdot {d} - {b} \\cdot {e2}) / {det} = {x0}$ and "
            f"$y = ({a} \\cdot {e2} - {e1} \\cdot {c}) / {det} = {y0}$. "
            f"Therefore $x + y = {x0} + {y0} = {ans}$. Final answer: $\\boxed{{{ans}}}$."
        )
        sol_b = (
            f"1. Determinant: $D = {a}({d}) - ({b})({c}) = {det}$.\n"
            f"2. Solve coordinates: $x = {x0}$, $y = {y0}$.\n"
            f"3. Sum: $x + y = {x0} + {y0} = {ans}$.\n"
            f"$\\boxed{{{ans}}}$"
        )
        items.append(
            {
                "id": f"sc_math_alg_{idx:02d}",
                "domain": "algebra",
                "problem": prob,
                "answer": str(ans),
                "style_a": sol_a,
                "style_b": sol_b if idx < 4 else None,
            }
        )

    # 2. Number Theory / Modular Arithmetic & Divisors (10 items)
    nt_params = [
        (7, 11, 23), (5, 13, 29), (11, 17, 31), (6, 19, 37), (8, 15, 41),
        (9, 14, 43), (12, 19, 47), (10, 21, 53), (13, 18, 59), (15, 22, 61),
    ]
    for idx, (a, b, m) in enumerate(nt_params):
        k = 3 + (idx % 4)
        rem = (pow(a, k, m) + b * a) % m
        ak = pow(a, k, m)
        ba = (b * a) % m
        prob = f"Find the remainder when ${a}^{{{k}}} + {b} \\cdot {a}$ is divided by ${m}$."
        sol_a = (
            f"Computing modulo ${m}$, we have ${a}^{{{k}}} \\equiv {ak} \\pmod{{{m}}}$ and "
            f"${b} \\cdot {a} = {b * a} \\equiv {ba} \\pmod{{{m}}}$. "
            f"Adding gives ${ak} + {ba} = {ak + ba} \\equiv {rem} \\pmod{{{m}}}$. "
            f"Hence the remainder is $\\boxed{{{rem}}}$."
        )
        sol_b = (
            f"1. Power mod ${m}$: ${a}^{{{k}}} \\equiv {ak} \\pmod{{{m}}}$.\n"
            f"2. Product mod ${m}$: ${b} \\cdot {a} \\equiv {ba} \\pmod{{{m}}}$.\n"
            f"3. Combine: $({ak} + {ba}) \\bmod {m} = {rem}$.\n"
            f"$\\boxed{{{rem}}}$"
        )
        items.append(
            {
                "id": f"sc_math_nt_{idx:02d}",
                "domain": "number_theory",
                "problem": prob,
                "answer": str(rem),
                "style_a": sol_a,
                "style_b": sol_b if idx < 4 else None,
            }
        )

    # 3. Combinatorics & Discrete Probability (10 items)
    comb_params = [
        (8, 3), (9, 4), (10, 3), (11, 4), (12, 3),
        (7, 4), (10, 4), (9, 3), (13, 3), (11, 3),
    ]
    for idx, (n, r) in enumerate(comb_params):
        total = math.comb(n, r)
        # Subset avoiding one designated element
        avoid = math.comb(n - 1, r)
        with_elem = total - avoid
        prob = (
            f"A committee of ${r}$ members is chosen from ${n}$ distinct candidates, including Alice. "
            f"How many distinct committees include Alice?"
        )
        sol_a = (
            f"Fix Alice in the committee; we must choose the remaining ${r - 1}$ members from the other ${n - 1}$ candidates. "
            f"This equals $\\binom{{{n - 1}}}{{{r - 1}}} = {with_elem}$ "
            f"(equivalently $\\binom{{{n}}}{{{r}}} - \\binom{{{n - 1}}}{{{r}}} = {total} - {avoid} = {with_elem}$). "
            f"Thus the count is $\\boxed{{{with_elem}}}$."
        )
        sol_b = (
            f"1. Reserve Alice, leaving ${r - 1}$ seats from ${n - 1}$ people.\n"
            f"2. Count combinations: $\\binom{{{n - 1}}}{{{r - 1}}} = {with_elem}$.\n"
            f"$\\boxed{{{with_elem}}}$"
        )
        items.append(
            {
                "id": f"sc_math_comb_{idx:02d}",
                "domain": "combinatorics",
                "problem": prob,
                "answer": str(with_elem),
                "style_a": sol_a,
                "style_b": sol_b if idx < 3 else None,
            }
        )

    # 4. Analytic Geometry / Right-Triangle & Circle Metrics (10 items)
    geom_params = [
        (3, 4), (5, 12), (8, 15), (7, 24), (9, 40),
        (6, 8), (10, 24), (9, 12), (12, 16), (15, 20),
    ]
    for idx, (a, b) in enumerate(geom_params):
        c = math.isqrt(a * a + b * b)
        assert c * c == a * a + b * b
        inradius = (a + b - c) // 2
        area = (a * b) // 2
        ans = area + inradius
        prob = (
            f"A right triangle has legs of lengths ${a}$ and ${b}$. "
            f"Let $A$ be its area and $r$ be its inradius. Find $A + r$."
        )
        sol_a = (
            f"The hypotenuse is $c = \\sqrt{{{a}^2 + {b}^2}} = \\sqrt{{{a * a + b * b}}} = {c}$. "
            f"The area is $A = \\frac{{1}}{{2}}({a})({b}) = {area}$, and the inradius of a right triangle is "
            f"$r = \\frac{{{a} + {b} - {c}}}{{2}} = {inradius}$. "
            f"Therefore $A + r = {area} + {inradius} = {ans}$, giving $\\boxed{{{ans}}}$."
        )
        sol_b = (
            f"1. Hypotenuse: $c = \\sqrt{{{a}^2 + {b}^2}} = {c}$.\n"
            f"2. Area and inradius: $A = {area}$, $r = ({a}+{b}-{c})/2 = {inradius}$.\n"
            f"3. Sum: $A + r = {ans}$.\n"
            f"$\\boxed{{{ans}}}$"
        )
        items.append(
            {
                "id": f"sc_math_geom_{idx:02d}",
                "domain": "geometry",
                "problem": prob,
                "answer": str(ans),
                "style_a": sol_a,
                "style_b": sol_b if idx < 3 else None,
            }
        )

    # 5. Calculus / Polynomial Definite Integrals (10 items)
    calc_params = [
        (3, 2, 1, 2), (6, 4, 3, 2), (3, -2, 5, 3), (9, 2, -1, 2), (3, 6, 2, 3),
        (6, -4, 1, 3), (12, 2, 4, 2), (3, 4, 7, 2), (6, 6, -2, 3), (9, -4, 3, 2),
    ]
    for idx, (a, b, c, u) in enumerate(calc_params):
        # Integral_0^u (a x^2 + b x + c) dx = (a/3)u^3 + (b/2)u^2 + c u
        val = (a // 3) * (u**3) + (b // 2) * (u**2) + c * u
        prob = (
            f"Evaluate the definite integral "
            f"$\\int_0^{{{u}}} ({a}x^2 {'+' if b >= 0 else '-'} {abs(b)}x {'+' if c >= 0 else '-'} {abs(c)})\\,dx$."
        )
        sol_a = (
            f"An antiderivative is $F(x) = {a // 3}x^3 {'+' if b >= 0 else '-'} {abs(b // 2)}x^2 "
            f"{'+' if c >= 0 else '-'} {abs(c)}x$. "
            f"Evaluating from $0$ to ${u}$ gives $F({u}) - F(0) = {a // 3}({u}^3) {'+' if b >= 0 else '-'} "
            f"{abs(b // 2)}({u}^2) {'+' if c >= 0 else '-'} {abs(c)}({u}) = {val}$. "
            f"Thus the integral equals $\\boxed{{{val}}}$."
        )
        sol_b = (
            f"1. Antiderivative: $F(x) = {a // 3}x^3 {'+' if b >= 0 else '-'} {abs(b // 2)}x^2 {'+' if c >= 0 else '-'} {abs(c)}x$.\n"
            f"2. Evaluate at $x={u}$: $F({u}) = {val}$ and $F(0) = 0$.\n"
            f"$\\boxed{{{val}}}$"
        )
        items.append(
            {
                "id": f"sc_math_calc_{idx:02d}",
                "domain": "calculus",
                "problem": prob,
                "answer": str(val),
                "style_a": sol_a,
                "style_b": sol_b if idx < 3 else None,
            }
        )

    # 6. Linear Algebra / 2x2 Matrix Trace & Determinant Identities (10 items)
    la_params = [
        (4, 2, 1, 5), (6, -1, 3, 2), (7, 4, 2, 3), (5, 3, -2, 4), (8, 5, 1, 2),
        (3, 7, 2, 6), (9, -2, 4, 1), (4, 6, 3, 8), (5, -3, 2, 7), (6, 5, 4, 9),
    ]
    for idx, (a, b, c, d) in enumerate(la_params):
        tr = a + d
        det = a * d - b * c
        # Trace(A^2) = tr(A)^2 - 2 det(A)
        tr_a2 = tr * tr - 2 * det
        prob = (
            f"Let $A = \\begin{{pmatrix}} {a} & {b} \\\\ {c} & {d} \\end{{pmatrix}}$. "
            f"Compute $\\operatorname{{tr}}(A^2)$."
        )
        sol_a = (
            f"We have $\\operatorname{{tr}}(A) = {a} + {d} = {tr}$ and $\\det(A) = ({a})({d}) - ({b})({c}) = {det}$. "
            f"By the Cayley-Hamilton identity, $\\operatorname{{tr}}(A^2) = \\operatorname{{tr}}(A)^2 - 2\\det(A) = "
            f"{tr}^2 - 2({det}) = {tr * tr} - {2 * det} = {tr_a2}$. "
            f"Hence $\\boxed{{{tr_a2}}}$."
        )
        sol_b = (
            f"1. Invariants: $\\operatorname{{tr}}(A) = {tr}$, $\\det(A) = {det}$.\n"
            f"2. Identity: $\\operatorname{{tr}}(A^2) = {tr}^2 - 2({det}) = {tr_a2}$.\n"
            f"$\\boxed{{{tr_a2}}}$"
        )
        items.append(
            {
                "id": f"sc_math_la_{idx:02d}",
                "domain": "linear_algebra",
                "problem": prob,
                "answer": str(tr_a2),
                "style_a": sol_a,
                "style_b": sol_b if idx < 3 else None,
            }
        )

    assert len(items) == 60
    assert sum(1 for x in items if x["style_b"] is not None) == 20
    return items


def compute_style_masks(
    tokenizer: Any,
    problem: str,
    solution: str,
    template_text: str,
) -> dict[str, Any]:
    """Compute exact token IDs and three strictly separated masks:
    ``full_solution_positions``, ``equation_positions``, and ``final_answer_positions``.
    """
    messages = [
        {"role": "system", "content": "__EDGETHINK_NO_THINK__"},
        {"role": "user", "content": problem},
        {"role": "assistant", "content": solution},
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        chat_template=template_text,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    # Tokenize with character offsets using either transformers or LocalGemma4Tokenizer
    if hasattr(tokenizer, "_tokenizer"):
        encoding = tokenizer._tokenizer.encode(rendered, add_special_tokens=False)
        input_ids = [int(t) for t in encoding.ids]
        offsets = [tuple(o) for o in encoding.offsets]
    else:
        enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        input_ids = [int(t) for t in enc["input_ids"]]
        offsets = [tuple(o) for o in enc["offset_mapping"]]

    bos_id = int(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else 2
    if not input_ids or input_ids[0] != bos_id:
        input_ids = [bos_id, *input_ids]
        offsets = [(0, 0), *offsets]

    hdr = rendered.find(ASSISTANT_HEADER)
    if hdr == -1:
        raise ValueError("Assistant header missing in rendered template")
    body_start = hdr + len(ASSISTANT_HEADER)
    end = rendered.find(TURN_END, body_start)
    body_end = end + len(TURN_END) if end != -1 else len(rendered)

    # Equation character spans strictly inside assistant solution body
    eq_spans: list[tuple[int, int]] = []
    for m in _EQ_SPAN_RE.finditer(rendered, body_start, body_end):
        eq_spans.append((m.start(), m.end()))

    # Final \boxed{...} answer span strictly inside assistant solution body
    boxed_spans: list[tuple[int, int]] = []
    matches = list(_BOXED_RE.finditer(rendered, body_start, body_end))
    if matches:
        m_last = matches[-1]
        start_inner = m_last.end()
        depth = 1
        idx = start_inner
        while idx < body_end and depth > 0:
            ch = rendered[idx]
            if ch == "\\":
                idx += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    boxed_spans.append((start_inner, idx))
                    break
            idx += 1

    full_pos: list[int] = []
    eq_pos: list[int] = []
    ans_pos: list[int] = []
    for pos in range(1, len(input_ids)):
        cs, ce = offsets[pos]
        if ce <= cs:
            continue
        if body_start <= cs and ce <= body_end:
            full_pos.append(pos)
            if any(cs < e and ce > s for s, e in eq_spans):
                eq_pos.append(pos)
            if any(cs < e and ce > s for s, e in boxed_spans):
                ans_pos.append(pos)

    return {
        "input_ids": input_ids,
        "full_solution_positions": full_pos,
        "equation_positions": eq_pos,
        "final_answer_positions": ans_pos,
        "target_utf8_bytes": len(rendered[body_start:body_end].encode("utf-8")),
    }


def model_lineup(*, include_g0: bool, g0_repo_id: Optional[str] = None, g0_sha256: Optional[str] = None) -> list[dict[str, Any]]:
    """Return the 7-model (or 6-model if ``include_g0=False``) lineup, ALL with canary enabled."""
    specs = [{**m, "run_canary": True} for m in p02.MODEL_SPECS]
    if include_g0:
        specs.append(
            {
                "id": "g0_cont1",
                "label": "G0 v5 (Step 75 Matched Continuation Control)",
                "kind": "hub" if g0_repo_id else "pack_g0_master",
                "repo_id": g0_repo_id,
                "revision": None,
                "expected_safetensors_sha256": g0_sha256,
                "run_canary": True,
            }
        )
    return specs


def build_corpus_file(out_path: Path) -> dict[str, Any]:
    items = _build_60_independent_math_items()
    # Verify zero exact or 13-gram overlap with local dev_math (NEVER touches reference/)
    dev_math_path = REPO_ROOT / "artifacts" / "retention_suites" / "dev_math.jsonl"
    dev_texts: list[str] = []
    if dev_math_path.is_file():
        for line in dev_math_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                dev_texts.append(str(json.loads(line).get("problem", "")).lower())
    dev_13grams = set()
    for t in dev_texts:
        w = t.split()
        for i in range(max(0, len(w) - 12)):
            dev_13grams.add(tuple(w[i : i + 13]))

    for item in items:
        assert extract_boxed_answer(item["style_a"]) == item["answer"]
        if item["style_b"] is not None:
            assert extract_boxed_answer(item["style_b"]) == item["answer"]
        w = item["problem"].lower().split()
        for i in range(max(0, len(w) - 12)):
            if tuple(w[i : i + 13]) in dev_13grams:
                raise RuntimeError(f"13-gram overlap with dev_math in {item['id']}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "path": str(out_path),
        "n_problems": len(items),
        "n_style_b_pairs": sum(1 for x in items if x["style_b"] is not None),
        "sha256": digest,
        "dev_math_13gram_overlaps": 0,
    }


def _score_positions_summary(lps: Sequence[float], positions: Sequence[int]) -> dict[str, Any]:
    if not positions:
        return {"n_tokens": 0, "sum_nll_nats": 0.0, "mean_nll_nats": None, "bpt": None}
    sum_nll = float(-sum(lps))
    mean_nll = sum_nll / len(lps)
    return {
        "n_tokens": len(lps),
        "sum_nll_nats": round(sum_nll, 6),
        "mean_nll_nats": round(mean_nll, 6),
        "bpt": round(mean_nll / math.log(2.0), 6),
    }


def _paired_bpt_bootstrap(
    a_items: Mapping[str, Mapping[str, Any]],
    b_items: Mapping[str, Mapping[str, Any]],
    mask_key: str,
    *,
    resamples: int = 4000,
    seed: int = 20261209,
) -> dict[str, Any]:
    import random  # noqa: PLC0415

    ids = sorted(set(a_items) & set(b_items))
    a_nll = [float(a_items[i][mask_key]["sum_nll_nats"]) for i in ids]
    b_nll = [float(b_items[i][mask_key]["sum_nll_nats"]) for i in ids]
    a_toks = [int(a_items[i][mask_key]["n_tokens"]) for i in ids]
    b_toks = [int(b_items[i][mask_key]["n_tokens"]) for i in ids]
    tot_a, tot_b = sum(a_toks), sum(b_toks)
    if tot_a == 0 or tot_b == 0:
        return {"n_items": len(ids), "n_tokens_arm": tot_a, "n_tokens_base": tot_b, "delta_bpt": None, "ci95": [None, None]}
    obs_a = (sum(a_nll) / tot_a) / math.log(2.0)
    obs_b = (sum(b_nll) / tot_b) / math.log(2.0)
    rng = random.Random(seed)
    n = len(ids)
    diffs = []
    for _ in range(resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        ta = sum(a_toks[k] for k in idxs)
        tb = sum(b_toks[k] for k in idxs)
        if ta > 0 and tb > 0:
            diffs.append(((sum(a_nll[k] for k in idxs) / ta) - (sum(b_nll[k] for k in idxs) / tb)) / math.log(2.0))
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
    return {
        "n_items": n,
        "n_tokens_arm": tot_a,
        "n_tokens_base": tot_b,
        "arm_bpt": round(obs_a, 6),
        "base_bpt": round(obs_b, 6),
        "delta_bpt": round(obs_a - obs_b, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
    }


def _aggregate_per_item(per_item: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mk in ("full_solution", "equation_tokens", "final_answer_tokens"):
        n_tok = sum(int(x[mk]["n_tokens"]) for x in per_item)
        s_nll = sum(float(x[mk]["sum_nll_nats"]) for x in per_item)
        if n_tok > 0:
            mean_n = s_nll / n_tok
            out[mk] = {
                "n_items": len(per_item),
                "n_tokens": n_tok,
                "sum_nll_nats": round(s_nll, 6),
                "mean_nll_nats": round(mean_n, 6),
                "bpt": round(mean_n / math.log(2.0), 6),
            }
        else:
            out[mk] = {"n_items": len(per_item), "n_tokens": 0, "sum_nll_nats": 0.0, "mean_nll_nats": None, "bpt": None}
    return out


def score_model_command(args: argparse.Namespace) -> int:
    """Child process: load ONE model in vLLM, run mandatory canary, score 60 style-A + 20 style-B items."""
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    started = time.monotonic()
    model_dir = Path(args.model)
    acct = p02._safetensors_accounting(model_dir)
    if args.expected_sha256 and acct["single_safetensors_sha256"] != args.expected_sha256:
        raise RuntimeError(
            f"{args.model_id}: safetensors SHA-256 {acct['single_safetensors_sha256']} != {args.expected_sha256}"
        )

    t0 = time.monotonic()
    llm = LLM(
        model=str(model_dir),
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        seed=0,
        enable_prefix_caching=False,
        enforce_eager=True,
    )
    load_seconds = round(time.monotonic() - t0, 2)
    tokenizer = llm.get_tokenizer()
    template_text = TEMPLATE_PATH.read_text(encoding="utf-8")

    canary = p02.verify_prompt_logprobs_canary(llm, tokenizer)
    result: dict[str, Any] = {
        "model_id": args.model_id,
        "label": args.label,
        "model_dir": str(model_dir),
        "load_seconds": load_seconds,
        **acct,
        "canary": {
            "passed": canary["passed"],
            "max_diff_1_vs_5_nats": canary["max_diff_prompt_lp1_vs_lp5"],
            "max_prefix_diff_nats": canary["max_prefix_vs_prompt_abs_diff"],
            "prefix_top20_matched_positions": canary["prefix_top20_matched_positions"],
            "coherent_nll_nats": canary["coherent_nll_nats"],
            "shuffled_nll_nats": canary["shuffled_nll_nats"],
        },
    }
    if not canary["passed"]:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"model_id": args.model_id, "canary_passed": False, "canary": canary}), flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)

    corpus = [json.loads(ln) for ln in Path(args.corpus).read_text(encoding="utf-8").splitlines() if ln.strip()]
    entries: list[tuple[str, str, str, dict[str, Any]]] = []
    for item in corpus:
        entries.append((item["id"], item["domain"], "style_a", compute_style_masks(tokenizer, item["problem"], item["style_a"], template_text)))
        if item.get("style_b"):
            entries.append((item["id"], item["domain"], "style_b", compute_style_masks(tokenizer, item["problem"], item["style_b"], template_text)))

    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    outputs = llm.generate([{"prompt_token_ids": e[3]["input_ids"]} for e in entries], sp, use_tqdm=False)

    per_a: list[dict[str, Any]] = []
    per_b: list[dict[str, Any]] = []
    for (iid, dom, style_tag, masks), out in zip(entries, outputs, strict=True):
        ids = masks["input_ids"]
        lps_full = pc.extract_scored_logprobs(ids, out.prompt_logprobs, score_positions=masks["full_solution_positions"])
        lps_eq = pc.extract_scored_logprobs(ids, out.prompt_logprobs, score_positions=masks["equation_positions"])
        lps_ans = pc.extract_scored_logprobs(ids, out.prompt_logprobs, score_positions=masks["final_answer_positions"])
        rec = {
            "id": iid,
            "domain": dom,
            "style": style_tag,
            "target_utf8_bytes": masks["target_utf8_bytes"],
            "full_solution": _score_positions_summary(lps_full, masks["full_solution_positions"]),
            "equation_tokens": _score_positions_summary(lps_eq, masks["equation_positions"]),
            "final_answer_tokens": _score_positions_summary(lps_ans, masks["final_answer_positions"]),
        }
        if style_tag == "style_a":
            per_a.append(rec)
        else:
            per_b.append(rec)

    b_ids = {r["id"] for r in per_b}
    per_a_sub20 = [r for r in per_a if r["id"] in b_ids]
    fa_probe = None
    if getattr(args, "probe_final_answer_precision", False):
        # Measure packed-kernel numerical precision specifically on final_answer_positions (first 20 style_a items):
        # 1) prompt_logprobs=1 vs prompt_logprobs=5; 2) prefix-step decode (max_tokens=1, logprobs=20) vs prompt_logprobs=1.
        probe_entries = [e for e in entries if e[2] == "style_a"][:20]
        sp5 = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=5)
        outs5 = llm.generate([{"prompt_token_ids": e[3]["input_ids"]} for e in probe_entries], sp5, use_tqdm=False)
        prefix_prompts: list[dict[str, Any]] = []
        prefix_meta: list[tuple[str, int, int, float]] = []
        diffs_1v5: list[float] = []
        out_map = {(e[0], e[2]): out for e, out in zip(entries, outputs, strict=True)}
        for (iid, _dom, st, masks), o5 in zip(probe_entries, outs5, strict=True):
            o1 = out_map[(iid, st)]
            ids = masks["input_ids"]
            pos_list = masks["final_answer_positions"]
            lp1 = pc.extract_scored_logprobs(ids, o1.prompt_logprobs, score_positions=pos_list)
            lp5 = pc.extract_scored_logprobs(ids, o5.prompt_logprobs, score_positions=pos_list)
            for p_idx, v1, v5 in zip(pos_list, lp1, lp5, strict=True):
                diffs_1v5.append(abs(float(v1) - float(v5)))
                prefix_prompts.append({"prompt_token_ids": ids[:p_idx]})
                prefix_meta.append((iid, p_idx, int(ids[p_idx]), float(v1)))
        sp_step = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        outs_step = llm.generate(prefix_prompts, sp_step, use_tqdm=False)
        signed_diffs_nats: list[float] = []
        matched = 0
        for (_iid, _p_idx, target_tok, v1), o_st in zip(prefix_meta, outs_step, strict=True):
            step_lps = o_st.outputs[0].logprobs[0] if (o_st.outputs and o_st.outputs[0].logprobs) else {}
            if target_tok in step_lps:
                matched += 1
                v_step = float(step_lps[target_tok].logprob)
                signed_diffs_nats.append(v1 - v_step)
        ln2 = math.log(2.0)
        abs_nats = [abs(x) for x in signed_diffs_nats]
        fa_probe = {
            "n_items": len(probe_entries),
            "n_positions": len(prefix_meta),
            "top20_matched_positions": matched,
            "prompt_lp1_vs_lp5_max_abs_nats": round(max(diffs_1v5) if diffs_1v5 else 0.0, 8),
            "prompt_lp1_vs_lp5_max_abs_bpt": round((max(diffs_1v5) / ln2) if diffs_1v5 else 0.0, 8),
            "prefix_vs_prompt_max_abs_nats": round(max(abs_nats) if abs_nats else 0.0, 8),
            "prefix_vs_prompt_max_abs_bpt": round((max(abs_nats) / ln2) if abs_nats else 0.0, 8),
            "prefix_vs_prompt_mean_abs_bpt": round(((sum(abs_nats) / len(abs_nats)) / ln2) if abs_nats else 0.0, 8),
            "prefix_vs_prompt_rms_bpt": round((math.sqrt(sum(x * x for x in signed_diffs_nats) / len(signed_diffs_nats)) / ln2) if signed_diffs_nats else 0.0, 8),
            "prefix_vs_prompt_signed_bias_bpt": round(((sum(signed_diffs_nats) / len(signed_diffs_nats)) / ln2) if signed_diffs_nats else 0.0, 8),
        }

    result.update({
        "style_a_aggregate": _aggregate_per_item(per_a),
        "style_b_aggregate": _aggregate_per_item(per_b),
        "style_a_subset20_aggregate": _aggregate_per_item(per_a_sub20),
        "per_item_style_a": per_a,
        "per_item_style_b": per_b,
        "final_answer_precision_probe": fa_probe,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    })
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({
            "model_id": args.model_id,
            "canary_passed": True,
            "canary_max_prefix_nats": result["canary"]["max_prefix_diff_nats"],
            "full_bpt": result["style_a_aggregate"]["full_solution"]["bpt"],
            "eq_bpt": result["style_a_aggregate"]["equation_tokens"]["bpt"],
            "ans_bpt": result["style_a_aggregate"]["final_answer_tokens"]["bpt"],
            "elapsed_seconds": result["elapsed_seconds"],
        }),
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:  # noqa: BLE001
        pass
    os._exit(0)


def run_job(args: argparse.Namespace) -> int:
    """Inside HF RTX PRO 6000 job: run per-model canary + style-controlled likelihood across 6 or 7 models."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    import combined_deploy_21c3 as c3  # noqa: PLC0415
    import conventional_w4_23 as control  # noqa: PLC0415
    import h3_affine_23 as wave_c  # noqa: PLC0415
    import humming_int3_probe_21c1 as c1  # noqa: PLC0415

    started = time.monotonic()
    work, out, io_dir = Path(WORK), Path(WORK) / "out", Path(bundles.IO_DIR)
    publish_dir = Path(args.publish_dir)
    out.mkdir(parents=True, exist_ok=True)
    corpus_file = io_dir / "style_controlled_math_60.jsonl"
    c1.verify_sha256(corpus_file, args.corpus_sha256, "Style-controlled 60-problem math corpus")

    skip_set = {x.strip() for x in (getattr(args, "skip_models", "") or "").split(",") if x.strip()}
    lineup = [
        m for m in model_lineup(include_g0=not args.skip_g0, g0_repo_id=args.g0_repo_id, g0_sha256=args.g0_sha256)
        if m["id"] not in skip_set
    ]
    report: dict[str, Any] = {
        "stage": "w2_style_controlled_likelihood",
        "corpus_sha256": args.corpus_sha256,
        "models_planned": [m["id"] for m in lineup],
        "models_skipped": sorted(skip_set),
        "models": {},
        "passed": False,
    }

    def remaining() -> float:
        return float(args.budget_seconds) - (time.monotonic() - started)

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    publish()
    conv_source: Optional[Path] = None
    try:
        for spec in lineup:
            mid = spec["id"]
            if remaining() < 90:
                report["models"][mid] = {"status": "SKIPPED_BUDGET"}
                publish()
                continue
            model_dir: Optional[Path] = None
            cleanup_dir: Optional[Path] = None
            try:
                if spec["kind"] == "hub":
                    model_dir = work / f"model_{mid}"
                    snapshot_download(spec["repo_id"], revision=spec["revision"], local_dir=str(model_dir))
                    cleanup_dir = model_dir
                elif spec["kind"] == "pack_conv_w4":
                    if conv_source is None:
                        conv_source, trained = control.overlay_source(Path(args.conv_w4_train_dir), work / "conv_w4_src")
                        report["conv_w4_master"] = trained["decoder_master"]
                    model_dir = work / f"packed_{mid}"
                    pack_out = out / f"{mid}_pack.json"
                    cmd = [
                        sys.executable, "-u", str(SCRIPTS / "deploy_bench_22f.py"), "pack",
                        "--config", spec["pack_config"],
                        "--source", str(conv_source),
                        "--out-dir", str(model_dir),
                        "--out", str(pack_out),
                    ]
                    if spec.get("needs_moments"):
                        moments_local = work / wave_c.MOMENTS_FILE
                        if not moments_local.exists():
                            shutil.copy2(Path(args.calibration_dir) / wave_c.MOMENTS_FILE, moments_local)
                        cmd += ["--moments", str(moments_local)]
                    child_pack = c3._child(cmd, out / f"{mid}_pack.log", 300)
                    if child_pack["returncode"] != 0:
                        raise RuntimeError(f"pack {mid} failed rc={child_pack['returncode']}")
                    cleanup_dir = model_dir
                else:
                    raise RuntimeError(f"unsupported model kind {spec['kind']!r} (persist G0 packed repo first!)")

                score_out = out / f"model_{mid}.json"
                cmd = [
                    sys.executable, "-u", str(Path(__file__).resolve()), "score-model",
                    "--model-id", mid,
                    "--label", spec["label"],
                    "--model", str(model_dir),
                    "--corpus", str(corpus_file),
                    "--out", str(score_out),
                ]
                if spec.get("expected_safetensors_sha256"):
                    cmd += ["--expected-sha256", spec["expected_safetensors_sha256"]]
                if getattr(args, "probe_final_answer_precision", False):
                    cmd += ["--probe-final-answer-precision"]
                child = c3._child(cmd, out / f"{mid}_score.log", min(180, max(60, int(remaining() - 15))))
                body = json.loads(score_out.read_text(encoding="utf-8")) if score_out.exists() else {}
                report["models"][mid] = {
                    "status": "COMPLETED" if child["returncode"] == 0 else "FAILED",
                    "returncode": child["returncode"],
                    "seconds": child["seconds"],
                    "serialized_bytes": body.get("serialized_bytes"),
                    "single_safetensors_sha256": body.get("single_safetensors_sha256"),
                    "canary": body.get("canary"),
                    "final_answer_precision_probe": body.get("final_answer_precision_probe"),
                    "style_a_aggregate": body.get("style_a_aggregate"),
                    "style_b_aggregate": body.get("style_b_aggregate"),
                    "style_a_subset20_aggregate": body.get("style_a_subset20_aggregate"),
                    "tail": child["tail"][-8:],
                }
                publish()
                if child["returncode"] != 0:
                    raise RuntimeError(f"scoring {mid} failed rc={child['returncode']}")
            finally:
                if cleanup_dir is not None:
                    shutil.rmtree(cleanup_dir, ignore_errors=True)
        report["passed"] = all(report["models"].get(s["id"], {}).get("status") == "COMPLETED" for s in lineup)
    except Exception as error:  # noqa: BLE001
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        shutil.rmtree(work / "conv_w4_src", ignore_errors=True)
        publish()
    print(json.dumps({"passed": report["passed"], "error": report.get("error")}, indent=2), flush=True)
    return 0 if report["passed"] else 1


def analyze_results(results_dir: Path, out_path: Path) -> dict[str, Any]:
    """Aggregate per-model style-controlled NLL (full, equation, final-answer), paired CIs, and canary errors."""
    model_files = sorted(results_dir.glob("model_*.json"))
    models_out: dict[str, Any] = {}
    per_item_a: dict[str, dict[str, Any]] = {}
    per_item_b: dict[str, dict[str, Any]] = {}
    for mf in model_files:
        data = json.loads(mf.read_text(encoding="utf-8"))
        mid = data["model_id"]
        canary = data.get("canary", {})
        max_nats = canary.get("max_prefix_diff_nats")
        if data.get("per_item_style_a"):
            per_item_a[mid] = {r["id"]: r for r in data["per_item_style_a"]}
        if data.get("per_item_style_b"):
            per_item_b[mid] = {r["id"]: r for r in data["per_item_style_b"]}

        style_gap_ci = None
        if mid in per_item_a and mid in per_item_b:
            style_gap_ci = {
                mk: _paired_bpt_bootstrap(per_item_b[mid], per_item_a[mid], mk)
                for mk in ("full_solution", "equation_tokens", "final_answer_tokens")
            }

        models_out[mid] = {
            "label": data.get("label"),
            "serialized_bytes": data.get("serialized_bytes"),
            "single_safetensors_sha256": data.get("single_safetensors_sha256"),
            "canary_passed": canary.get("passed"),
            "canary_max_diff_1_vs_5_nats": canary.get("max_diff_1_vs_5_nats"),
            "canary_max_prefix_diff_nats": max_nats,
            "canary_max_prefix_diff_bpt": round(max_nats / math.log(2.0), 6) if max_nats is not None else None,
            "style_a": data.get("style_a_aggregate"),
            "style_b_subset20": data.get("style_b_aggregate"),
            "style_a_subset20": data.get("style_a_subset20_aggregate"),
            "style_gap_b_minus_a_bpt": (
                round(
                    data["style_b_aggregate"]["full_solution"]["bpt"]
                    - data["style_a_subset20_aggregate"]["full_solution"]["bpt"],
                    6,
                )
                if data.get("style_b_aggregate") and data.get("style_a_subset20_aggregate")
                else None
            ),
            "style_gap_b_minus_a_ci95": style_gap_ci,
            "final_answer_precision_probe": data.get("final_answer_precision_probe"),
        }

    # Key paired cross-model contrasts across all 3 masks
    paired_contrasts: dict[str, Any] = {}
    for arm_id, base_id in (
        ("h3_qat_4", "stock_bf16"),
        ("h3_qat_4", "google_w4_qat"),
        ("h3_qat_4", "h3_affine_4"),
        ("h3_qat_4", "w4_4"),
        ("g1_cur1", "h3_qat_4"),
        ("g0_cont1", "h3_qat_4"),
        ("g0_cont1", "g1_cur1"),
        ("g0_cont1", "stock_bf16"),
        ("google_w4_qat", "stock_bf16"),
    ):
        if arm_id in per_item_a and base_id in per_item_a:
            paired_contrasts[f"{arm_id}_minus_{base_id}"] = {
                mk: _paired_bpt_bootstrap(per_item_a[arm_id], per_item_a[base_id], mk)
                for mk in ("full_solution", "equation_tokens", "final_answer_tokens")
            }

    summary = {
        "schema_version": "w2_style_controlled_likelihood_v1",
        "results_dir": str(results_dir),
        "models_scored": len(models_out),
        "models": models_out,
        "paired_contrasts_style_a_bpt": paired_contrasts,
        "caveat": (
            "Conditional likelihood differences across checkpoints reflect both mathematical capability and "
            "surface-style alignment; lower NLL does not establish causal proof or a universal intelligence metric."
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_bundle(
    run_name: str,
    *,
    include_g0: bool,
    corpus_sha256: str = "",
    g0_repo_id: Optional[str] = None,
    g0_sha256: Optional[str] = None,
    skip_models: str = "",
    timeout_minutes: int = TIMEOUT_MINUTES,
    cap_dollars: float = CAP_DOLLARS,
    probe_final_answer_precision: bool = False,
) -> bundles.Bundle:
    import conventional_w4_23 as control  # noqa: PLC0415
    import h3_affine_23 as wave_c  # noqa: PLC0415

    mount = jobs.OUTPUT_MOUNT
    skip_flag = "" if include_g0 else " --skip-g0"
    g0_flag = f" --g0-repo-id {g0_repo_id}" if (include_g0 and g0_repo_id) else ""
    g0_sha_flag = f" --g0-sha256 {g0_sha256}" if (include_g0 and g0_sha256) else ""
    skip_models_flag = f" --skip-models {skip_models}" if skip_models else ""
    probe_flag = " --probe-final-answer-precision" if probe_final_answer_precision else ""
    sha_flag = f" --corpus-sha256 {corpus_sha256}" if corpus_sha256 else ""
    remote = f"{REMOTE_ROOT}/{run_name}"
    shell = (
        f"python3 -u scripts/edgethink/run_style_controlled_likelihood.py run-job "
        f"--conv-w4-train-dir {mount}/{control.REMOTE_ROOT}/train "
        f"--calibration-dir {mount}/{wave_c.CALIBRATION_REMOTE} "
        f"--publish-dir {mount}/{remote} --budget-seconds {max(120, (timeout_minutes - 1) * 60)}"
        f"{sha_flag}{skip_flag}{g0_flag}{g0_sha_flag}{skip_models_flag}{probe_flag}"
    )
    return bundles.Bundle(
        name=f"edgethink-w2-style-{run_name}".replace("_", "-"),
        flavor=FLAVOR,
        image=jobs.VLLM_IMAGE,
        timeout_minutes=timeout_minutes,
        remote=remote,
        shell=shell,
        cap_dollars=cap_dollars,
        staged_bytes=int(5e6),
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
    )


def plan_run(*, include_g0: bool, g0_repo_id: Optional[str] = None, g0_sha256: Optional[str] = None) -> dict[str, Any]:
    lineup = model_lineup(include_g0=include_g0, g0_repo_id=g0_repo_id, g0_sha256=g0_sha256)
    est_min_per_hub = 1.65
    est_min_per_pack = 2.65
    est_total_min = sum(est_min_per_hub if m["kind"] == "hub" else est_min_per_pack for m in lineup) + 0.5
    corpus_sha = p02.sha256_file(DEFAULT_CORPUS) if DEFAULT_CORPUS.is_file() else ""
    bundle = build_bundle("style_run1", include_g0=include_g0, corpus_sha256=corpus_sha, g0_repo_id=g0_repo_id, g0_sha256=g0_sha256)
    max_cost = bundles.worst_case_dollars(bundle)
    bundles.require_within_cap(bundle, 0.0)
    return {
        "status": "READY" if (not include_g0 or g0_repo_id) else "HELD_PENDING_G0_REPO",
        "flavor": FLAVOR,
        "timeout_minutes": TIMEOUT_MINUTES,
        "worst_case_cost_usd": round(max_cost, 4),
        "cap_usd": CAP_DOLLARS,
        "models_count": len(lineup),
        "model_ids": [m["id"] for m in lineup],
        "estimated_runtime_minutes": round(est_total_min, 2),
        "estimated_cost_usd": round(est_total_min * 2.75 / 60.0, 4),
        "fits_17m_budget": est_total_min < TIMEOUT_MINUTES - 1.0,
        "per_model_canary_enabled": all(m["run_canary"] for m in lineup),
    }


def submit_command(args: argparse.Namespace) -> int:
    corpus_p = Path(args.corpus)
    corpus_sha = p02.sha256_file(corpus_p)
    include_g0 = not args.skip_g0
    skip_set = {x.strip() for x in (args.skip_models or "").split(",") if x.strip()}
    lineup = [
        m for m in model_lineup(include_g0=include_g0, g0_repo_id=args.g0_repo_id, g0_sha256=args.g0_sha256)
        if m["id"] not in skip_set
    ]
    if include_g0 and "g0_cont1" not in skip_set and not args.g0_repo_id:
        print("stopped: --g0-repo-id is required for 7-model run (or pass --skip-g0 for 6-model fallback)")
        return 2
    bundle = build_bundle(
        args.run_tag,
        include_g0=include_g0,
        corpus_sha256=corpus_sha,
        g0_repo_id=args.g0_repo_id,
        g0_sha256=args.g0_sha256,
        skip_models=args.skip_models,
        timeout_minutes=args.timeout_minutes,
        cap_dollars=args.cap_dollars,
        probe_final_answer_precision=args.probe_final_answer_precision,
    )
    results = ("report.json", *(f"model_{m['id']}.json" for m in lineup))
    try:
        record = bundles.launch(
            bundle,
            args.bucket,
            {"style_controlled_math_60.jsonl": corpus_p},
            submit=args.launch,
            wait=args.wait,
            spent_dollars=args.spent_dollars,
            results=results,
            out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )
    except (ValueError, RuntimeError, OSError) as error:
        print(f"stopped: {error}")
        return 2
    print(json.dumps(record, indent=2, default=str))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 2 Item C Style-Controlled Predictive Likelihood.")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build-corpus")
    b.add_argument("--out", type=Path, default=DEFAULT_CORPUS)

    pl = sub.add_parser("plan")
    pl.add_argument("--skip-g0", action="store_true")
    pl.add_argument("--g0-repo-id", default=None)
    pl.add_argument("--g0-sha256", default=None)

    sb = sub.add_parser("submit")
    sb.add_argument("--bucket", default="johannn05/edgethink-runs")
    sb.add_argument("--run-tag", default="style_run1")
    sb.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    sb.add_argument("--skip-g0", action="store_true")
    sb.add_argument("--g0-repo-id", default=None)
    sb.add_argument("--g0-sha256", default=None)
    sb.add_argument("--skip-models", default="", help="Comma-separated model IDs already completed in a prior run")
    sb.add_argument("--timeout-minutes", type=int, default=TIMEOUT_MINUTES)
    sb.add_argument("--cap-dollars", type=float, default=CAP_DOLLARS)
    sb.add_argument("--probe-final-answer-precision", action="store_true")
    sb.add_argument("--spent-dollars", type=float, default=0.0)
    sb.add_argument("--launch", action="store_true")
    sb.add_argument("--wait", action="store_true")

    rj = sub.add_parser("run-job")
    for flag in ("--conv-w4-train-dir", "--calibration-dir", "--publish-dir", "--corpus-sha256"):
        rj.add_argument(flag, required=True)
    rj.add_argument("--budget-seconds", type=float, required=True)
    rj.add_argument("--skip-g0", action="store_true")
    rj.add_argument("--g0-repo-id", default=None)
    rj.add_argument("--g0-sha256", default=None)
    rj.add_argument("--skip-models", default="")
    rj.add_argument("--probe-final-answer-precision", action="store_true")

    sm = sub.add_parser("score-model")
    for flag in ("--model-id", "--label", "--model", "--corpus", "--out"):
        sm.add_argument(flag, required=True)
    sm.add_argument("--expected-sha256", default=None)
    sm.add_argument("--probe-final-answer-precision", action="store_true")

    an = sub.add_parser("analyze")
    an.add_argument("--results-dir", type=Path, required=True)
    an.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "build-corpus":
        info = build_corpus_file(args.out)
        print(json.dumps(info, indent=2))
        return 0
    if args.command == "plan":
        print(json.dumps(plan_run(include_g0=not args.skip_g0, g0_repo_id=args.g0_repo_id, g0_sha256=args.g0_sha256), indent=2))
        return 0
    if args.command == "submit":
        return submit_command(args)
    if args.command == "run-job":
        return run_job(args)
    if args.command == "score-model":
        return score_model_command(args)
    if args.command == "analyze":
        res = analyze_results(args.results_dir, args.out)
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
