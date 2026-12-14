"""Synthetic regression & security tests for Section 4 S4 TheoremQA sensitivity audit.

Covers:
1. Canonical S4 owner-gold schema (``gold_answer``) and exact parity with frozen
   ``s4_advmath_runner.score_s4_pool()`` across both subsets and overall S4.
2. Fractions, symbolic expressions (pi, sqrt, log_2, e, scientific notation),
   exact integers (no float tolerance), numerical tolerances (frozen 1e-2 floor vs
   1% relative), regex-mangling rescues, and regex-mangling false positives.
3. Known mislabeled item (``s4-theoremqa_math-191``) leave-one-out sensitivity
   and zero gold-answer exposure in aggregate JSON output.
4. Fail-loud schema checks for missing/empty ``gold_answer``, wrong legacy key
   ``gold``, missing IDs, mismatched ID sets, and missing optional fields.
5. Safe numeric parsing security & DoS audit: zero ``eval``/``exec``/``sympify``/
   ``parse_expr``/``parse_latex`` calls in the addendum module, rejection of hostile
   code-execution payloads, free variables, booleans, and exponent/nesting DoS.
"""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s4_advmath_runner as s4_runner  # noqa: E402
import supp_reporting_audit_addendum as audit_mod  # noqa: E402


def _make_cand(
    boxed: str | None,
    *,
    idx: int = 0,
    valid: bool = True,
    tokens: int = 120,
    lp: float = -0.05,
    raw_text: str | None = None,
) -> dict[str, Any]:
    if raw_text is None:
        raw_text = f"<|channel>thought\nWork.\n<channel|>\\boxed{{{boxed}}}" if boxed is not None else "<|channel>thought\nCut off"
    return {
        "attempt_idx": idx,
        "seed": idx * 1009,
        "text": raw_text,
        "prompt_tokens": 64,
        "completion_tokens": tokens,
        "finish_reason": "stop" if valid else "length",
        "truncated": not valid,
        "request_wall_seconds": 1.0,
        "mode_compliant": valid,
        "valid_format": valid and boxed is not None,
        "extracted_boxed": boxed if valid else None,
        "confidence_valid": valid and boxed is not None,
        "missing_confidence_reason": None if (valid and boxed is not None) else "no_valid_boxed_answer",
        "boxed_span_mean_lp": lp if (valid and boxed is not None) else None,
        "boxed_span_min_lp": lp if (valid and boxed is not None) else None,
        "boxed_token_count": 3 if (valid and boxed is not None) else 0,
        "answer_span_mean_lp": lp if (valid and boxed is not None) else None,
        "seq_mean_lp": -0.2,
        "text_offset_mode": "ok",
    }


def test_safe_eval_numeric_boxed_valid_fractions_and_symbolics() -> None:
    cases = [
        ("0", 0.0),
        ("0.00581", 0.00581),
        ("1,234.5", 1234.5),
        ("-2.5e-4", -2.5e-4),
        ("1.5 \\times 10^{-3}", 1.5e-3),
        ("1/2", 0.5),
        ("21/11", 21.0 / 11.0),
        ("\\frac{1}{651}", 1.0 / 651.0),
        ("\\dfrac{25}{242}", 25.0 / 242.0),
        ("\\tfrac{12.5}{121}", 12.5 / 121.0),
        ("-\\frac{\\pi}{12}", -math.pi / 12.0),
        ("\\frac{8}{\\pi^3}", 8.0 / (math.pi ** 3)),
        ("6/\\pi^3", 6.0 / (math.pi ** 3)),
        ("\\frac{1}{\\sqrt{\\pi}}", 1.0 / math.sqrt(math.pi)),
        ("\\frac{1}{2} \\log_2(1.01)", 0.5 * math.log2(1.01)),
        ("\\log_{10}(1000)", 3.0),
        ("\\sqrt[3]{27}", 3.0),
        ("e^{-2}", math.exp(-2.0)),
        ("2e^{-4}", 2.0 * math.exp(-4.0)),
        ("\\left(\\frac{2}{\\pi^4}\\right).", 2.0 / (math.pi ** 4)),
        ("$\\ln(e^3)$", 3.0),
    ]
    for expr, expected in cases:
        got = audit_mod.safe_eval_numeric_boxed(expr)
        assert got is not None, f"Failed to parse legitimate numeric expression: {expr!r}"
        assert math.isclose(got, expected, rel_tol=1e-9, abs_tol=1e-12), f"{expr!r}: got {got}, expected {expected}"


def test_safe_eval_numeric_boxed_rejects_hostile_free_vars_and_dos() -> None:
    # Side-effect sentinel: must NEVER be mutated by any payload
    marker = {"triggered": False}

    def _boom() -> int:
        marker["triggered"] = True
        return 1

    hostile_and_invalid = [
        None,
        "",
        "   ",
        "Yes",
        "\\text{Yes}",
        "t/2",
        "\\frac{2t e^{-4t}}{1 - 2e^{-4t}}",
        "\\frac{e^{4t} - e^{2t}}{4t}",
        "x + 1",
        "nan",
        "inf",
        "-inf",
        "True",
        "False",
        "__import__('os').system('echo pwned')",
        "__import__('builtins').eval('1+1')",
        "open('README.md').read()",
        "(lambda: 1)()",
        "().__class__.__bases__[0].__subclasses__()",
        "eval('2+2')",
        "exec('x=1')",
        "getattr(pi, '__class__')",
        "[1, 2, 3]",
        "{1: 2}",
        "1; 2",
        "10^{999999999}",
        "2^3^4",
        "2^10",  # Ambiguous unbraced multi-digit exponent rejected (never misread as 2**1 * 0)
        "9999^9999",
        "9999^{9999}",
        "exp(10000)",
        "1/0",
        "\\sqrt{-1}",
        "\\log(0)",
        "1" + "+1" * 150,
        "(" * 50 + "1" + ")" * 50,
        "1\\frac{1}{2}",  # Ambiguous mixed number rejected
    ]
    for payload in hostile_and_invalid:
        assert audit_mod.safe_eval_numeric_boxed(payload) is None, f"Should reject payload: {payload!r}"
    assert marker["triggered"] is False


def test_addendum_source_contains_no_eval_exec_or_sympify() -> None:
    """Static AST audit guaranteeing zero eval/exec/compile/sympify/parse_expr/parse_latex calls."""
    src_path = SCRIPTS_DIR / "supp_reporting_audit_addendum.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_names = {"eval", "exec", "compile", "__import__", "sympify", "parse_expr", "parse_latex"}
    forbidden_attrs = {"eval", "exec", "sympify", "parse_expr", "parse_latex"}
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forbidden_names:
                found.append(node.func.id)
            elif isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_attrs:
                found.append(node.func.attr)
    assert found == [], f"Forbidden dynamic parsing/exec calls found in addendum script: {found}"


def test_s4_sensitivity_canonical_schema_subset_overall_mislabeled_and_frozen_parity(tmp_path: Path) -> None:
    """End-to-end synthetic S4 pool validating canonical schema, tolerances, parity, and mislabeled sensitivity."""
    gold_items = [
        # 1. Omni-MATH exact symbolic (no float tolerance)
        {
            "id": "s4-omni_math-000",
            "source_subset": "omni_math",
            "source_origin": "Synthetic_Omni",
            "subdomain": "Algebra",
            "difficulty": 6.0,
            "difficulty_tier": "medium_hard_5_6",
            "answer_type": "exact_sympy",
            "gold_answer": "5",
        },
        # 2. AIME exact integer (MUST NOT get float tolerance: 42.005 != 42)
        {
            "id": "s4-aime_pre2024-001",
            "source_subset": "aime_pre2024",
            "source_origin": "AIME_2020_1",
            "subdomain": "AIME_2016_2023",
            "difficulty": 6.5,
            "difficulty_tier": "aime_2016_2023",
            "answer_type": "aime_integer",
            "gold_answer": "42",
        },
        # 3. TheoremQA exact integer (MUST NOT get float tolerance)
        {
            "id": "s4-theoremqa_math-002",
            "source_subset": "theoremqa_math",
            "source_origin": "TheoremQA_10",
            "subdomain": "TheoremQA_integer",
            "difficulty": 6.0,
            "difficulty_tier": "tqa_integer",
            "answer_type": "theoremqa_integer",
            "gold_answer": "17",
        },
        # 4. TheoremQA float: symbolic fraction RESCUED by safe numeric parser (\frac{8}{\pi^3} = 0.258012 vs 0.258)
        # Frozen regex mangles \frac{8}{\pi^3} -> 83.0 (FAIL); safe parser -> 0.258012 (PASS both frozen_tol and rel1pct)
        {
            "id": "s4-theoremqa_math-003",
            "source_subset": "theoremqa_math",
            "source_origin": "TheoremQA_11",
            "subdomain": "TheoremQA_float",
            "difficulty": 6.0,
            "difficulty_tier": "tqa_float",
            "answer_type": "theoremqa_float",
            "gold_answer": "0.258",
        },
        # 5. TheoremQA float: frozen regex FALSE POSITIVE (gold=12.0, boxed='1/2' -> regex turns '1/2' into 12.0!)
        # Safe numeric parser evaluates 0.5 != 12.0 -> rejects false positive!
        {
            "id": "s4-theoremqa_math-004",
            "source_subset": "theoremqa_math",
            "source_origin": "TheoremQA_12",
            "subdomain": "TheoremQA_float",
            "difficulty": 6.0,
            "difficulty_tier": "tqa_float",
            "answer_type": "theoremqa_float",
            "gold_answer": "12.0",
        },
        # 6. TheoremQA float: sub-0.01 floor sensitivity (gold=0.0058, boxed=\frac{1}{651}=0.001536, 73% relative error)
        # Passes frozen abs_tol=0.01 under safe_frozen_tol, FAILS strict 1% relative tolerance (rel1pct)!
        {
            "id": "s4-theoremqa_math-005",
            "source_subset": "theoremqa_math",
            "source_origin": "TheoremQA_13",
            "subdomain": "TheoremQA_float",
            "difficulty": 6.0,
            "difficulty_tier": "tqa_float",
            "answer_type": "theoremqa_float",
            "gold_answer": "0.0058",
        },
        # 7. Known mislabeled binary item s4-theoremqa_math-191 (model emits Yes / \text{Yes}; gold sentinel 98765.4321)
        {
            "id": "s4-theoremqa_math-191",
            "source_subset": "theoremqa_math",
            "source_origin": "TheoremQA_191",
            "subdomain": "TheoremQA_float",
            "difficulty": 6.0,
            "difficulty_tier": "tqa_float",
            "answer_type": "theoremqa_float",
            "gold_answer": "98765.4321",
        },
    ]

    pool_records = [
        {
            "id": "s4-omni_math-000",
            "source_subset": "omni_math",
            "answer_type": "exact_sympy",
            "candidates": [_make_cand("5", idx=i) for i in range(5)],
        },
        {
            "id": "s4-aime_pre2024-001",
            "source_subset": "aime_pre2024",
            "answer_type": "aime_integer",
            # 42.005 is within 0.01 of 42, but exact integer MUST reject it!
            "candidates": [_make_cand("42.005", idx=i) for i in range(5)],
        },
        {
            "id": "s4-theoremqa_math-002",
            "source_subset": "theoremqa_math",
            "answer_type": "theoremqa_integer",
            "candidates": [_make_cand("17.001", idx=i) for i in range(5)],
        },
        {
            "id": "s4-theoremqa_math-003",
            "source_subset": "theoremqa_math",
            "answer_type": "theoremqa_float",
            "candidates": [_make_cand("\\frac{8}{\\pi^3}", idx=i) for i in range(5)],
        },
        {
            "id": "s4-theoremqa_math-004",
            "source_subset": "theoremqa_math",
            "answer_type": "theoremqa_float",
            "candidates": [_make_cand("1/2", idx=i) for i in range(5)],
        },
        {
            "id": "s4-theoremqa_math-005",
            "source_subset": "theoremqa_math",
            "answer_type": "theoremqa_float",
            "candidates": [_make_cand("\\frac{1}{651}", idx=i) for i in range(5)],
        },
        {
            "id": "s4-theoremqa_math-191",
            "source_subset": "theoremqa_math",
            "answer_type": "theoremqa_float",
            "candidates": [_make_cand("\\text{Yes}" if i % 2 else "Yes", idx=i) for i in range(5)],
        },
    ]

    pool_path = tmp_path / "synthetic_s4_pool.jsonl"
    pool_path.write_text("\n".join(json.dumps(r) for r in pool_records) + "\n", encoding="utf-8")

    # Compare against frozen s4_advmath_runner.score_s4_pool()
    frozen_report = s4_runner.score_s4_pool(gold_items=gold_items, pool_records=pool_records, n_random_seeds=5, n_bootstrap=20)
    sens = audit_mod.score_s4_theoremqa_float_sensitivity(
        owner_gold=gold_items,
        pool_jsonl=pool_path,
        arm_id="h3_qat_4",
    )

    assert sens["schema"] == "edgethink.s4_tqa_float_sensitivity.v2"
    assert sens["gold_or_prompts_exposed"] is False
    assert sens["canonical_gold_field"] == "gold_answer"
    assert sens["safe_numeric_parser"] == "ast_allowlist_zero_eval"
    assert sens["n_total_items"] == 7
    assert sens["n_theoremqa_math_items"] == 5
    assert sens["n_theoremqa_float_items"] == 4

    # Zero gold leakage check
    serialized = json.dumps(sens)
    assert "98765.4321" not in serialized

    # Exact 1-to-1 parity between frozen_report and sensitivity report's frozen baseline
    ov_f = frozen_report["overall_200"]
    ov_s = sens["overall_s4"]["policies"]
    assert ov_s["standalone_k1_exact_no_tqa_tol"]["frozen_accuracy"] == ov_f["standalone_k1_exact_no_tqa_tol"]
    assert ov_s["standalone_k1_strict"]["frozen_accuracy"] == ov_f["standalone_k1_strict"]
    assert ov_s["frozen_balanced_core_strict"]["frozen_accuracy"] == ov_f["frozen_balanced_core_strict"]
    assert ov_s["uniform_k5_majority_strict"]["frozen_accuracy"] == ov_f["uniform_k5_majority_strict"]
    assert ov_s["oracle_pass_at_5_strict"]["frozen_accuracy"] == ov_f["oracle_pass_at_5_strict"]

    # Check exact-integer non-tolerance: items 001 (42.005) and 002 (17.001) must be 0 under ALL branches!
    # So overall k1:
    # - exact: 1/7 (only item 000)
    # - frozen_regex: 2/7 (item 000 + FALSE POSITIVE item 004 '1/2' -> 12.0!)
    # - safe_frozen_tol: 3/7 (item 000 + rescued 003 + sub-0.01 floor item 005; item 004 false pos removed!)
    # - safe_rel1pct: 2/7 (item 000 + rescued 003; item 004 false pos AND 73%-wrong item 005 both rejected!)
    assert ov_s["standalone_k1_exact_no_tqa_tol"]["frozen_correct"] == 1
    assert ov_s["standalone_k1_strict"]["frozen_correct"] == 2
    assert ov_s["standalone_k1_strict"]["corrected_safe_frozen_tol_correct"] == 3
    assert ov_s["standalone_k1_strict"]["rescued_items"] == 2  # items 003 and 005
    assert ov_s["standalone_k1_strict"]["lost_items"] == 1  # item 004 regex false positive
    assert ov_s["standalone_k1_strict"]["corrected_safe_rel1pct_correct"] == 2  # items 000 and 003 only

    # Check theoremqa_float candidate-level counters (4 items x 5 cands = 20 cands)
    cstats = sens["theoremqa_float_candidates"]
    assert cstats["n_candidates"] == 20
    assert cstats["safe_numeric_parseable_candidates"] == 15  # 15 numeric, 5 'Yes'
    assert cstats["unparseable_non_numeric_valid_candidates"] == 5
    assert cstats["frozen_only_false_positive_candidates"] == 5  # item 004
    assert cstats["safe_numeric_rescued_candidates"] == 10  # items 003 + 005
    assert cstats["all_k5_frozen_regex_tol_correct"] == 5
    assert cstats["all_k5_safe_numeric_frozen_tol_correct"] == 10
    assert cstats["all_k5_safe_numeric_rel1pct_correct"] == 5

    # Check theoremqa_math subset (n=5: 1 int + 4 float)
    tqa_m = sens["theoremqa_math_subset"]
    assert tqa_m["n_items"] == 5
    assert tqa_m["policies"]["standalone_k1_strict"]["frozen_correct"] == 1
    assert tqa_m["policies"]["standalone_k1_strict"]["corrected_safe_frozen_tol_correct"] == 2
    assert tqa_m["policies"]["standalone_k1_strict"]["corrected_safe_rel1pct_correct"] == 1

    # Check mislabeled item sensitivity (excluding s4-theoremqa_math-191)
    mis = sens["mislabeled_item_sensitivity"]
    assert mis["known_mislabeled_item_id"] == "s4-theoremqa_math-191"
    assert mis["item_status"]["present_in_pool"] is True
    assert mis["item_status"]["n_safe_numeric_parseable"] == 0
    assert mis["theoremqa_float_excluding_mislabeled"]["n_items"] == 3
    assert mis["theoremqa_math_excluding_mislabeled"]["n_items"] == 4
    assert mis["overall_s4_excluding_mislabeled"]["n_items"] == 6
    assert mis["overall_s4_excluding_mislabeled"]["policies"]["standalone_k1_strict"]["corrected_safe_rel1pct_accuracy"] == round(2 / 6, 4)


def test_s4_sensitivity_missing_fields_fail_loud_and_optional_fields_graceful(tmp_path: Path) -> None:
    pool_rec = {
        "id": "s4-theoremqa_math-001",
        "source_subset": "theoremqa_math",
        "answer_type": "theoremqa_float",
        # Missing optional keys like confidence_valid, boxed_span_mean_lp, completion_tokens, text
        "candidates": [
            {"valid_format": False, "extracted_boxed": None},
            {"valid_format": True, "extracted_boxed": "\\frac{1}{2}"},
        ],
    }
    pool_path = tmp_path / "minimal_pool.jsonl"
    pool_path.write_text(json.dumps(pool_rec) + "\n", encoding="utf-8")

    # 1. Legacy wrong field name 'gold' must fail loud naming 'gold_answer'
    with pytest.raises(ValueError, match="gold_answer"):
        audit_mod.score_s4_theoremqa_float_sensitivity(
            owner_gold=[{"id": "s4-theoremqa_math-001", "gold": "0.5"}],
            pool_jsonl=pool_path,
            arm_id="h3_qat_4",
        )

    # 2. Empty/None gold_answer must fail loud
    with pytest.raises(ValueError, match="empty/None"):
        audit_mod.score_s4_theoremqa_float_sensitivity(
            owner_gold=[{"id": "s4-theoremqa_math-001", "gold_answer": "   "}],
            pool_jsonl=pool_path,
            arm_id="h3_qat_4",
        )

    # 3. Mismatched ID sets must fail loud
    with pytest.raises(ValueError, match="ID sets do not match"):
        audit_mod.score_s4_theoremqa_float_sensitivity(
            owner_gold=[{"id": "s4-theoremqa_math-999", "gold_answer": "0.5"}],
            pool_jsonl=pool_path,
            arm_id="h3_qat_4",
        )

    # 4. Valid canonical schema with missing optional candidate fields succeeds cleanly
    res = audit_mod.score_s4_theoremqa_float_sensitivity(
        owner_gold=[{"id": "s4-theoremqa_math-001", "answer_type": "theoremqa_float", "gold_answer": "0.5"}],
        pool_jsonl=pool_path,
        arm_id="h3_qat_4",
    )
    assert res["n_total_items"] == 1
    assert res["overall_s4"]["policies"]["standalone_k1_strict"]["corrected_safe_rel1pct_correct"] == 0
    assert res["overall_s4"]["policies"]["oracle_pass_at_5_strict"]["corrected_safe_rel1pct_correct"] == 1
    assert res["mislabeled_item_sensitivity"]["item_status"]["present_in_pool"] is False
