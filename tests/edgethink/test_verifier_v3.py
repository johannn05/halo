"""Independent analytical regression tests for V3-A deterministic verifier (pH mixtures & series).

Tests:
1. Reproducible V2 false final confirmations on strong acid/base pH mixtures and exact series,
   verifying V3-A eliminates them while preserving 100% coverage on accurate answers.
2. Boundary cases (equivalence point pH=7.00, ultra-dilute water autoionization, r=0, r=1,
   negative b/r, float64 overflow guard > 2**52, alternate phrasings & unit variants).
3. Applicability / out-of-scope guards returning inconclusive (pOH, weak/diprotic acids/bases,
   non-25 degC / non-standard Kw, infinite series, modular series, multi-part prompts).
4. Independent analytical fixtures documenting the known Ohm's law and Arrhenius rounding-boundary
   discrepancies without expanding V3-A patch scope beyond pH and series.
5. Exact V2 parity on all unaffected families and paired V2-vs-V3 rescue replay.
"""

from __future__ import annotations

import math
import random
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "edgethink"
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import edgethink_eval_suite as eval_suite  # noqa: E402
import edgethink_live_runner as v2_runner  # noqa: E402
import plan_b_campaign as campaign  # noqa: E402
import verified_solver as vs  # noqa: E402
import verifier_v3 as v3  # noqa: E402


def _make_blind(item_id: str, domain: str, prompt: str, family: str = "test_fam") -> dict[str, Any]:
    return {
        "id": item_id,
        "split": "unit_test",
        "domain": domain,
        "family": family,
        "root_id": item_id,
        "is_robustness_variant": False,
        "thinking": True,
        "prompt": prompt,
        "messages": eval_suite.math_messages(prompt),
        "tools": None,
    }


def _make_cand(answer_str: str, *, attempt_idx: int = 0, tokens: int = 120) -> v2_runner.CandidateTrace:
    text = f"<|channel>thought\ncomputed<channel|>The final answer is \\boxed{{{answer_str}}}."
    return v2_runner.CandidateTrace(
        attempt_idx=attempt_idx,
        seed=attempt_idx * 1009,
        text=text,
        completion_tokens=tokens,
        prompt_tokens_initial=80,
        prompt_tokens_continuation=0,
        finish_reason="stop",
        truncated=False,
        aborted_early=False,
        discarded_tokens=0,
        two_stage_continued=False,
        mean_logprob=-0.02,
        wall_seconds=0.1,
        gpu_seconds=0.1,
        extracted_key=answer_str,
        valid_format=True,
    )


def _run_v2(item: dict[str, Any], answer_str: str, executor: vs.ToolExecutor) -> str:
    cand = _make_cand(answer_str)
    v2_runner._verify_candidates_with_dispatcher(blind_item=item, candidates=[cand], executor=executor)
    return str(cand.verifier_status)


def _run_v3(item: dict[str, Any], answer_str: str, executor: vs.ToolExecutor) -> tuple[str, Any]:
    cand = _make_cand(answer_str)
    v3.verify_candidates_v3(blind_item=item, candidates=[cand], executor=executor)
    return str(cand.verifier_status), cand.verifier_details


@pytest.fixture(scope="module")
def local_exec() -> vs.LocalBoundedToolExecutor:
    ex = vs.LocalBoundedToolExecutor()
    yield ex
    ex.close()


# ---------------------------------------------------------------------------
# 1. Strong Acid / Strong Base Mixture pH — Defect, Boundaries & Out-of-Scope
# ---------------------------------------------------------------------------


def test_ph_reproduces_v2_false_confirmations_and_v3_fixes_acidic_and_basic(local_exec: vs.LocalBoundedToolExecutor) -> None:
    # Acidic analytical fixture: 100 mL of 0.30 M HCl + 50 mL of 0.19 M NaOH
    # mol H+ = 0.030, mol OH- = 0.0095 -> [H+] = 0.0205 / 0.150 = 0.1366667 M -> pH = 0.864338 -> gold 0.86
    prompt_acid = (
        "Calculate the pH at 25 degC after combining 100 mL of 0.30 M strong acid HCl with "
        "50 mL of 0.19 M strong base NaOH (assume additive volumes). Round to 2 decimal places."
    )
    item_acid = _make_blind("unit-ph-acid", "stem", prompt_acid, "fin_ph_strong_acid_base_mix")
    # Grader gold check (0.86, tol 1% => max(0.005, 0.0086) = 0.0086)
    gold_item_acid = {
        **item_acid,
        "answer_type": "numeric",
        "answer": "0.86",
        "gold": "0.86",
        "gold_unit": None,
        "tolerance": 0.01,
    }
    assert eval_suite.grade_suite_item(gold_item_acid, _make_cand("0.86").text)["strict_correct"] is True
    for bad_ans in ("0.84", "0.85", "0.88", "0.89"):
        assert eval_suite.grade_suite_item(gold_item_acid, _make_cand(bad_ans).text)["strict_correct"] is False
        # V2 falsely confirms ALL four wrong answers because abs_tol=0.03!
        assert _run_v2(item_acid, bad_ans, local_exec) == "confirmed"
        # V3 strictly falsifies them!
        verdict, _ = _run_v3(item_acid, bad_ans, local_exec)
        assert verdict == v3.VERDICT_FALSIFIED, f"expected falsified for {bad_ans}, got {verdict}"

    # Boundary value 0.87 (|0.87 - 0.86| = 0.01 > 0.0086 grader fail, |0.87 - 0.8643| = 0.0057 < 0.00864):
    # V2 falsely confirms; V3 refuses confirmation and returns inconclusive!
    assert eval_suite.grade_suite_item(gold_item_acid, _make_cand("0.87").text)["strict_correct"] is False
    assert _run_v2(item_acid, "0.87", local_exec) == "confirmed"
    v_edge, _ = _run_v3(item_acid, "0.87", local_exec)
    assert v_edge == v3.VERDICT_INCONCLUSIVE

    # Accurate answers still 100% confirmed by V3
    for ok_ans in ("0.86", "0.864", "0.8643"):
        v_ok, details = _run_v3(item_acid, ok_ans, local_exec)
        assert v_ok == v3.VERDICT_CONFIRMED
        assert details["scope"] == v2_runner.VERIFIER_SCOPE_FINAL

    # Basic analytical fixture: 40 mL of 0.10 M HCl + 120 mL of 0.15 M NaOH
    # mol OH- excess = 0.018 - 0.004 = 0.014; Vtot = 0.160 -> [OH-] = 0.0875 -> pH = 12.9420 -> gold 12.94
    prompt_base = (
        "Mix 40 mL of 0.10 M HCl with 120 mL of 0.15 M NaOH at 25 degC "
        "(assume additive volumes and K_w = 1e-14). Find the resulting solution pH, rounded to 2 decimal places."
    )
    item_base = _make_blind("unit-ph-base", "stem", prompt_base, "fin_ph_strong_acid_base_mix")
    gold_item_base = {
        **item_base,
        "answer_type": "numeric",
        "answer": "12.94",
        "gold": "12.94",
        "gold_unit": None,
        "tolerance": 0.01,
    }
    # 13.10 is +1.24% above 12.94 (grader False), yet V2 confirms because rel_tol=0.015 (1.5%!)
    assert eval_suite.grade_suite_item(gold_item_base, _make_cand("13.10").text)["strict_correct"] is False
    assert _run_v2(item_base, "13.10", local_exec) == "confirmed"
    assert _run_v3(item_base, "13.10", local_exec)[0] == v3.VERDICT_FALSIFIED
    # Sloppy 13.02 (+0.08 pH units = 0.62% relative) abstains cleanly as inconclusive rather than false confirm
    assert _run_v3(item_base, "13.02", local_exec)[0] == v3.VERDICT_INCONCLUSIVE
    # Accurate 12.94 is confirmed
    assert _run_v3(item_base, "12.94", local_exec)[0] == v3.VERDICT_CONFIRMED


def test_ph_boundary_equivalence_alternate_phrasings_and_out_of_scope(local_exec: vs.LocalBoundedToolExecutor) -> None:
    # Exact equivalence point (va*ma == vb*mb -> pH = 7.00): V2 crashes with error (log10(0)); V3 confirms 7.00!
    p_eq = "Mix 50 mL of 0.20 M HCl with 100 mL of 0.10 M NaOH at 25 degC. Find the resulting solution pH, rounded to 2 decimal places."
    it_eq = _make_blind("unit-ph-eq", "stem", p_eq)
    assert _run_v2(it_eq, "7.00", local_exec) == "error"
    assert _run_v3(it_eq, "7.00", local_exec)[0] == v3.VERDICT_CONFIRMED
    assert _run_v3(it_eq, "6.50", local_exec)[0] == v3.VERDICT_FALSIFIED

    # Ultra-dilute acid near neutrality (10^-7 M net excess -> [H+] = (1e-7 + sqrt(5e-14))/2 = 1.618e-7 -> pH = 6.79)
    p_dil = "Mix 50 mL of 0.0000002 M HCl with 50 mL of 0.0 M NaOH at 25 degC. Find the solution pH, rounded to 2 decimal places."
    it_dil = _make_blind("unit-ph-dil", "stem", p_dil)
    assert _run_v3(it_dil, "6.79", local_exec)[0] == v3.VERDICT_CONFIRMED
    # Naive -log10(1e-7) = 7.00 ignores water autoionization and is falsified!
    assert _run_v3(it_dil, "7.00", local_exec)[0] == v3.VERDICT_FALSIFIED

    # Reversed order (NaOH first, HCl second) + L units + HNO3/KOH
    p_rev = "Combine 0.05 L of 0.20 M KOH with 0.10 L of 0.30 M HNO3 at 25 degC. Calculate the pH rounded to 2 decimal places."
    # mol H+ = 0.030, mol OH- = 0.010 -> [H+] = 0.020 / 0.150 = 0.13333 -> pH = 0.87506 -> 0.88
    it_rev = _make_blind("unit-ph-rev", "stem", p_rev)
    assert _run_v3(it_rev, "0.88", local_exec)[0] == v3.VERDICT_CONFIRMED
    assert _run_v3(it_rev, "0.85", local_exec)[0] == v3.VERDICT_FALSIFIED

    # Incompatible unit on dimensionless pH must be falsified (not stripped!)
    assert _run_v3(it_rev, "0.88 M", local_exec)[0] == v3.VERDICT_FALSIFIED

    # Out-of-scope chemistry MUST return inconclusive (never fall through to V2!)
    out_of_scope_prompts = [
        # Asks for pOH instead of pH
        "Mix 100 mL of 0.30 M HCl with 50 mL of 0.10 M NaOH at 25 degC. Find the resulting solution pOH, rounded to 2 decimal places.",
        # Diprotic strong acid H2SO4
        "Mix 100 mL of 0.30 M H2SO4 with 50 mL of 0.10 M NaOH at 25 degC. Find the resulting pH, rounded to 2 decimal places.",
        # Weak acid buffer
        "Mix 100 mL of 0.30 M acetic acid (Ka = 1.8e-5) with 50 mL of 0.10 M NaOH at 25 degC. Find the pH.",
        # Non-25 degC temperature (Kw != 1e-14)
        "Mix 100 mL of 0.30 M HCl with 50 mL of 0.10 M NaOH at 50 degC (K_w = 5.47e-14). Find the pH.",
        # Multi-part prompt
        "Mix 100 mL of 0.30 M HCl with 50 mL of 0.10 M NaOH at 25 degC. Find the pH and also find the moles of NaCl formed.",
    ]
    for idx, pr in enumerate(out_of_scope_prompts):
        verdict, _ = _run_v3(_make_blind(f"unit-ph-oos-{idx}", "stem", pr), "1.00", local_exec)
        assert verdict == v3.VERDICT_INCONCLUSIVE, f"expected inconclusive for OOS prompt {idx}, got {verdict}"


# ---------------------------------------------------------------------------
# 2. Arithmetic / Geometric / Arithmetico-Geometric Series — Defect & Guards
# ---------------------------------------------------------------------------


def test_series_reproduces_v2_false_confirmations_and_v3_exact_integer_fix(local_exec: vs.LocalBoundedToolExecutor) -> None:
    # Exact sum_{k=1}^{10} (3k + (-2)) * 2^k = 51210
    exact_sum = sum((3 * k - 2) * (2**k) for k in range(1, 11))
    assert exact_sum == 51210
    prompt = "Evaluate sum_{k=1}^{10} (3k + (-2)) * 2^k. Give an exact integer."
    item = _make_blind("unit-ag-1", "math", prompt, "fin_arith_geom_series")

    # V2 falsely confirms off-by-1 and off-by-40 because of 1e-3 relative tolerance!
    for wrong in (str(exact_sum + 1), str(exact_sum - 1), str(exact_sum + 40), f"{exact_sum}.4"):
        assert _run_v2(item, wrong, local_exec) == "confirmed"
        assert _run_v3(item, wrong, local_exec)[0] == v3.VERDICT_FALSIFIED

    # V3 confirms exact integer (including comma-formatted exact integer and exact integer fraction)
    for exact in (str(exact_sum), "51,210", f"{exact_sum}/1"):
        verdict, details = _run_v3(item, exact, local_exec)
        assert verdict == v3.VERDICT_CONFIRMED
        assert details["scope"] == v2_runner.VERIFIER_SCOPE_FINAL


def test_series_boundaries_alternate_phrasings_and_overflow_guards(local_exec: vs.LocalBoundedToolExecutor) -> None:
    # Minus sign without nested parens: (3k - 2) * (-2)^k
    s_neg = sum((3 * k - 2) * ((-2) ** k) for k in range(1, 9))
    it_neg = _make_blind("unit-ag-neg", "math", "Evaluate sum_{k=1}^{8} (3k - 2) * (-2)^k. Give an exact integer.")
    assert _run_v3(it_neg, str(s_neg), local_exec)[0] == v3.VERDICT_CONFIRMED
    assert _run_v3(it_neg, str(s_neg + 1), local_exec)[0] == v3.VERDICT_FALSIFIED

    # Boundary r = 1 (V2 skipped r==1; V3 computes exact closed form)
    s_r1 = sum((4 * k + 3) * (1**k) for k in range(1, 15))
    it_r1 = _make_blind("unit-ag-r1", "math", "Evaluate sum_{k=1}^{14} (4k + 3) * 1^k. Give an exact integer.")
    assert _run_v3(it_r1, str(s_r1), local_exec)[0] == v3.VERDICT_CONFIRMED
    assert _run_v3(it_r1, str(s_r1 - 1), local_exec)[0] == v3.VERDICT_FALSIFIED

    # Pure arithmetic series (prose) & pure geometric series (prose + summation)
    # Arithmetic: a1=7, d=5, first 20 terms -> 20*(14 + 95)/2 = 1090
    it_ap = _make_blind(
        "unit-ap", "math",
        "An arithmetic series has first term 7 and common difference 5. Find the sum of the first 20 terms as an exact integer.",
    )
    assert _run_v3(it_ap, "1090", local_exec)[0] == v3.VERDICT_CONFIRMED
    assert _run_v3(it_ap, "1091", local_exec)[0] == v3.VERDICT_FALSIFIED

    # Geometric: a1=3, r=-2, first 10 terms -> 3*((-2)^10 - 1)/(-3) = -1023
    it_gp = _make_blind(
        "unit-gp", "math",
        "A geometric series has first term a_1 = 3 and common ratio r = -2. Compute the sum of the first 10 terms as an exact integer.",
    )
    assert _run_v3(it_gp, "-1023", local_exec)[0] == v3.VERDICT_CONFIRMED
    assert _run_v3(it_gp, "-1022", local_exec)[0] == v3.VERDICT_FALSIFIED

    # Summation geometric: sum_{k=1}^{8} 5 * 3^(k-1) = 5*(3^8 - 1)/2 = 16400
    it_gs = _make_blind("unit-gs", "math", "Evaluate sum_{k=1}^{8} 5 * 3^(k-1). Give an exact integer.")
    assert _run_v3(it_gs, "16400", local_exec)[0] == v3.VERDICT_CONFIRMED
    assert _run_v3(it_gs, "16401", local_exec)[0] == v3.VERDICT_FALSIFIED

    # Float64 overflow applicability guard (r=3, n=40 exceeds 2^52 -> MUST abstain as inconclusive, never fall back to V2!)
    it_big = _make_blind("unit-ag-big", "math", "Evaluate sum_{k=1}^{40} (2k + (1)) * 3^k. Give an exact integer.")
    assert _run_v3(it_big, "12345678901234567890", local_exec)[0] == v3.VERDICT_INCONCLUSIVE

    # Out-of-scope series prompts -> inconclusive
    for idx, pr in enumerate([
        "Evaluate the infinite geometric series sum_{k=1}^{\\infty} 3 * (1/2)^k.",
        "Evaluate sum_{k=1}^{10} (3k + 2) * 2^k mod 1000. Give the remainder.",
        "Evaluate sum_{k=1}^{8} (2k + 1) * 2^k and also find the sum of its digits.",
    ]):
        assert _run_v3(_make_blind(f"unit-ser-oos-{idx}", "math", pr), "42", local_exec)[0] == v3.VERDICT_INCONCLUSIVE


# ---------------------------------------------------------------------------
# 3. Documented Ohm's Law & Arrhenius Discrepancy Fixtures (Narrow Scope Kept!)
# ---------------------------------------------------------------------------


def test_documented_ohms_law_and_arrhenius_discrepancy_fixtures(local_exec: vs.LocalBoundedToolExecutor) -> None:
    """Verify independently constructed Ohm's law and Arrhenius boundary fixtures without scope creep."""
    # Ohm's law: V=14, R1=113, R2=24, R3=73 -> exact 0.1068198 A -> rounded gold 0.107 A
    ohm_prompt = (
        "A DC circuit has a 14 V voltage source connected in series with resistor R1 = 113 ohm, "
        "which then feeds a parallel combination of R2 = 24 ohm and R3 = 73 ohm. "
        "Calculate the total current drawn from the source in amperes (A), rounded to 3 decimal places."
    )
    ohm_item = _make_blind("unit-ohm-disc", "stem", ohm_prompt, "cal_ohms_series_parallel")
    ohm_gold = {**ohm_item, "answer_type": "numeric", "answer": "0.107", "gold": "0.107 A", "gold_unit": "A", "tolerance": 0.01}
    # 0.108 A passes 1% vs rounded gold 0.107 (0.935% <= 1%), fails 1% vs exact 0.10682 (1.093% > 1%)
    assert eval_suite.grade_suite_item(ohm_gold, _make_cand("0.108 A").text)["strict_correct"] is True
    assert _run_v2(ohm_item, "0.108 A", local_exec) == "falsified"
    # V3-A keeps narrow scope (delegates Ohm's law unchanged to V2; zero silent scope expansion!)
    v3_ohm, ohm_det = _run_v3(ohm_item, "0.108 A", local_exec)
    assert v3_ohm == "falsified"
    assert ohm_det["origin"] == "v2_delegated"

    # Arrhenius: Ea=68 kJ/mol, T1=20 degC, T2=57 degC -> check rounding-up boundary
    # Search deterministic params analytically: Ea=58, T1=22, T2=66 -> exact ratio check
    R = 8.314462618
    ea, t1, t2 = 62, 20, 58
    ratio = math.exp(-(ea * 1000.0 / R) * (1.0 / (t2 + 273.15) - 1.0 / (t1 + 273.15)))
    gold_2dp = round(ratio, 2)
    # Construct analytical boundary candidate where exact rounds up (find first small offset)
    for ea_try in range(40, 95):
        r_try = math.exp(-(ea_try * 1000.0 / R) * (1.0 / (60 + 273.15) - 1.0 / (20 + 273.15)))
        g_try = round(r_try, 2)
        if g_try - r_try > 0.004:
            ea, t1, t2, ratio, gold_2dp = ea_try, 20, 60, r_try, g_try
            break
    arr_prompt = (
        f"Given activation energy E_a = {ea} kJ/mol and R = 8.31446 J/(mol*K), calculate the Arrhenius rate "
        f"constant ratio k2/k1 between T1 = {t1} degC and T2 = {t2} degC. Give a dimensionless number rounded to 2 decimal places."
    )
    arr_item = _make_blind("unit-arr-disc", "stem", arr_prompt, "fin_arrhenius_rate_ratio")
    arr_gold = {**arr_item, "answer_type": "numeric", "answer": f"{gold_2dp:.2f}", "gold": f"{gold_2dp:.2f}", "gold_unit": None, "tolerance": 0.01}
    # Candidate sits inside 1% of rounded gold_2dp but > 1% of unrounded ratio
    cand_edge = f"{gold_2dp * 1.0099:.4f}"
    assert abs(float(cand_edge) - gold_2dp) <= 0.01 * gold_2dp
    assert abs(float(cand_edge) - ratio) > 0.01 * ratio
    assert eval_suite.grade_suite_item(arr_gold, _make_cand(cand_edge).text)["strict_correct"] is True
    assert _run_v2(arr_item, cand_edge, local_exec) == "falsified"
    # V3-A delegates Arrhenius unchanged (narrowly scoped patch!)
    v3_arr, arr_det = _run_v3(arr_item, cand_edge, local_exec)
    assert v3_arr == "falsified"
    assert arr_det["origin"] == "v2_delegated"


# ---------------------------------------------------------------------------
# 4. Coverage, Unaffected-Family Parity & Paired V2-vs-V3 Rescue Replay
# ---------------------------------------------------------------------------


def test_v3_preserves_100pct_coverage_on_fresh_correct_ph_and_series_and_parity_on_cal72(
    local_exec: vs.LocalBoundedToolExecutor,
) -> None:
    rng = random.Random(2026121199)
    # 40 fresh pH items: 100% confirmed on rounded gold, 0 false confirmations on wrong +0.025/+0.20 shifts
    for i in range(40):
        raw = eval_suite._fin_ph_strong_acid_base_mix(rng, reword=(i % 2 == 1))
        gold_str = f"{round(raw['solver_answer'], 2):.2f}"
        it = _make_blind(f"cov-ph-{i}", "stem", raw["prompt"], "fin_ph_strong_acid_base_mix")
        gold_it = {**it, "answer_type": "numeric", "answer": gold_str, "gold": gold_str, "gold_unit": None, "tolerance": 0.01}
        assert _run_v3(it, gold_str, local_exec)[0] == v3.VERDICT_CONFIRMED
        shift = max(0.025, 0.02 * abs(raw["solver_answer"]))
        wrong_str = f"{round(raw['solver_answer'] + shift, 2):.2f}"
        assert eval_suite.grade_suite_item(gold_it, _make_cand(wrong_str).text)["strict_correct"] is False
        assert _run_v3(it, wrong_str, local_exec)[0] == v3.VERDICT_FALSIFIED

    # 40 fresh arith_geom_series items: 100% confirmed on exact integer, 0 false confirmations on +1 shift
    for i in range(40):
        raw = eval_suite._fin_arith_geom_series(rng, reword=(i % 2 == 1))
        exact = int(raw["solver_answer"])
        it = _make_blind(f"cov-ag-{i}", "math", raw["prompt"], "fin_arith_geom_series")
        assert _run_v3(it, str(exact), local_exec)[0] == v3.VERDICT_CONFIRMED
        assert _run_v3(it, str(exact + 1), local_exec)[0] == v3.VERDICT_FALSIFIED

    # Unaffected Cal-72 math & STEM families: exact V2 parity
    cal72 = eval_suite.generate_cal72(seed=eval_suite.CAL72_DEV_SEED)
    for item in cal72:
        if item["domain"] not in ("math", "stem"):
            continue
        blind = eval_suite.make_blind_inference_item(item)
        ans = str(item["answer"])
        v2_s = _run_v2(blind, ans, local_exec)
        v3_s, _ = _run_v3(blind, ans, local_exec)
        assert v3_s == v2_s, f"Parity mismatch on unaffected {item['id']}: v2={v2_s} vs v3={v3_s}"


def test_paired_replay_v2_vs_v3_rescues_false_confirmation(local_exec: vs.LocalBoundedToolExecutor) -> None:
    """On identical candidate pool [wrong 0.88, right 0.86, right 0.86], V2 stops at K=1 wrong while V3 rescues."""
    prompt = (
        "Calculate the pH at 25 degC after combining 100 mL of 0.30 M strong acid HCl with "
        "50 mL of 0.19 M strong base NaOH (assume additive volumes). Round to 2 decimal places."
    )
    blind = _make_blind("replay-ph-0", "stem", prompt, "fin_ph_strong_acid_base_mix")
    blind["family_group"] = "ph_strong_acid_base_mix"
    pol = campaign.load_and_verify_frozen_policy(
        REPO_ROOT / "configs" / "edgethink" / "frozen_policies_b1r" / "frozen_policy_b1r_h3_qat_4.json"
    )
    pool = [
        {
            "attempt_idx": 0, "seed": 0, "text": _make_cand("0.88", attempt_idx=0).text,
            "completion_tokens": 120, "prompt_tokens": 80, "finish_reason": "stop", "truncated": False,
            "extracted_key": "0.88", "valid_format": True, "request_wall_seconds": 1.0,
        },
        {
            "attempt_idx": 1, "seed": 1009, "text": _make_cand("0.86", attempt_idx=1).text,
            "completion_tokens": 130, "prompt_tokens": 80, "finish_reason": "stop", "truncated": False,
            "extracted_key": "0.86", "valid_format": True, "request_wall_seconds": 1.1,
        },
        {
            "attempt_idx": 2, "seed": 2018, "text": _make_cand("0.86", attempt_idx=2).text,
            "completion_tokens": 125, "prompt_tokens": 80, "finish_reason": "stop", "truncated": False,
            "extracted_key": "0.86", "valid_format": True, "request_wall_seconds": 1.0,
        },
    ]
    res_v2 = v3.replay_balanced_verified_on_pool(
        blind_item=blind, candidate_pool=pool, policy=pol, executor=local_exec, verifier_version="v2"
    )
    res_v3 = v3.replay_balanced_verified_on_pool(
        blind_item=blind, candidate_pool=pool, policy=pol, executor=local_exec, verifier_version="v3a"
    )
    # V2 falsely confirms 0.88 at K=1 and stops!
    assert res_v2["stopped_at_k1"] is True
    assert res_v2["chosen_key"] == "0.88"
    assert res_v2["chosen_verifier_status"] == "confirmed"
    # V3 falsifies 0.88, escalates to K=2, confirms 0.86, and stops cleanly at K=2 with the right answer!
    assert res_v3["num_candidates_used"] == 2
    assert res_v3["chosen_key"] == "0.86"
    assert res_v3["chosen_verifier_status"] == "confirmed"


def test_v3a_validation_builder_runner_and_scorer_end_to_end(tmp_path: Path) -> None:
    """Verify 120-item fresh builder (outside Git), dry-run, mock K=3 runner, and aggregate-only scorer."""
    import json
    import build_v3a_validation_dataset as bld
    import v3a_validation_runner as vr

    # 1. Refuses writing inside Git repo
    with pytest.raises(ValueError):
        bld.build_dataset(seed=20261211999, out_dir=REPO_ROOT / "tmp_forbidden_v3a")

    # 2. Builds 120 items cleanly outside Git with zero overlap
    meta = bld.build_dataset(seed=20261211999, out_dir=tmp_path / "val_out")
    assert meta["n_total"] == 120
    assert meta["counts_by_family_group"] == {
        "ph_strong_acid_base_mix": 40,
        "arith_geom_series": 40,
        "unaffected_control": 40,
    }
    assert all(v == 0 for v in meta["screened_public_overlap_counts"].values())
    assert meta["gold_exposed_or_printed"] is False

    # 3. Verify dry-run CLI succeeds
    pol_path = REPO_ROOT / "configs" / "edgethink" / "frozen_policies_b1r" / "frozen_policy_b1r_h3_qat_4.json"
    assert vr.main([
        "run", "--model", "h3_qat_4", "--blind-items", meta["blind_path"], "--policy-json", str(pol_path)
    ]) == 0

    # 4. Run mock K=3 pool + paired V2/V3 verification + offline scorer on a 12-item slice (4 pH + 4 series + 4 ctrl)
    blind_all = [json.loads(ln) for ln in Path(meta["blind_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    gold_all = [json.loads(ln) for ln in Path(meta["gold_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    slice_idx = list(range(0, 4)) + list(range(40, 44)) + list(range(80, 84))
    blind_sub = [blind_all[i] for i in slice_idx]
    gold_sub = [gold_all[i] for i in slice_idx]
    gold_by_prompt = {g["prompt"]: g for g in gold_sub}

    def _mock_responder(prompt: str, max_tokens: int, seed: int) -> v2_runner.CompletionReply:
        # Attempt 0 produces a slightly wrong pH (+0.025) or off-by-1 series answer; attempt 1/2 produce exact gold!
        g = next(val for p, val in gold_by_prompt.items() if p in prompt)
        if seed == 0 and g["family_group"] == "ph_strong_acid_base_mix":
            ans = f"{float(g['answer']) + 0.025:.2f}"
        elif seed == 0 and g["family_group"] == "arith_geom_series":
            ans = str(int(g["answer"]) + 1)
        else:
            ans = str(g["gold"])
        return v2_runner.CompletionReply(
            text=f"<|channel>thought\nok<channel|>The final answer is \\boxed{{{ans}}}.",
            prompt_tokens=64, completion_tokens=40, finish_reason="stop",
            mean_logprob=-0.02, wall_seconds=0.05, gpu_seconds=0.05,
        )

    pol = campaign.load_and_verify_frozen_policy(pol_path)
    run_dir = tmp_path / "run_out"
    ex = vs.LocalBoundedToolExecutor()
    try:
        vr.run_v3a_validation(
            arm_id="h3_qat_4",
            blind_items=blind_sub,
            policy=pol,
            backend=v2_runner.MockCompletionBackend(_mock_responder),
            executor=ex,
            out_dir=run_dir,
            concurrency=2,
        )
    finally:
        ex.close()
    scored = vr.score_v3a_validation(gold_items=gold_sub, run_dir=run_dir, arm_id="h3_qat_4")
    assert scored["gold_or_prompts_exposed"] is False
    tgt = scored["groups"]["targeted_combined_80"]
    assert tgt["v2"]["balanced_verified"]["false_final_confirmations_candidates"] > 0
    assert tgt["v3a"]["balanced_verified"]["false_final_confirmations_candidates"] == 0
    assert tgt["v3a_vs_v2_rescues"] > 0
    assert tgt["v3a_vs_v2_regressions"] == 0
    assert scored["promotion_gates"]["all_prespecified_gates_passed"] is True
