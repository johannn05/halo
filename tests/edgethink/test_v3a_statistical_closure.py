"""Unit tests for scripts/edgethink/v3a_statistical_closure.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import v3a_statistical_closure as vsc  # noqa: E402


def test_clopper_pearson_zero_and_nonzero_exact_bounds():
    # k=0, n=40 -> 2-sided upper = 1 - 0.025^(1/40) = 0.088090, 1-sided upper = 1 - 0.05^(1/40) = 0.072160
    cp40 = vsc.clopper_pearson_ci(0, 40)
    assert cp40["clopper_pearson_95ci_two_sided"][0] == 0.0
    assert cp40["clopper_pearson_95ci_two_sided"][1] == pytest.approx(0.08809, abs=1e-4)
    assert cp40["exact_95_upper_one_sided"] == pytest.approx(0.07216, abs=1e-4)

    # k=0, n=120 -> 2-sided upper = 0.03027, 1-sided upper = 0.02466
    cp120 = vsc.clopper_pearson_ci(0, 120)
    assert cp120["clopper_pearson_95ci_two_sided"][1] == pytest.approx(0.03027, abs=1e-4)
    assert cp120["exact_95_upper_one_sided"] == pytest.approx(0.02466, abs=1e-4)

    # k=7, n=120 -> nonzero lower and upper bounds surround 7/120 = 0.058333
    cp7 = vsc.clopper_pearson_ci(7, 120)
    assert 0.02 < cp7["clopper_pearson_95ci_two_sided"][0] < cp7["rate"] < cp7["clopper_pearson_95ci_two_sided"][1] < 0.12


def test_exact_mcnemar_values():
    assert vsc.exact_mcnemar_two_sided(0, 7) == pytest.approx(0.015625, abs=1e-6)
    assert vsc.exact_mcnemar_two_sided(0, 6) == pytest.approx(0.03125, abs=1e-6)
    assert vsc.exact_mcnemar_two_sided(0, 5) == pytest.approx(0.0625, abs=1e-6)
    assert vsc.exact_mcnemar_two_sided(3, 0) == pytest.approx(0.25, abs=1e-6)
    assert vsc.exact_mcnemar_two_sided(0, 0) == 1.0


def test_s4_schema_fix_and_grader_independence_audits():
    s4 = vsc.audit_s4_schema_fix()
    assert s4["keyerror_gold_fix_verified"] is True
    assert s4["canonical_schema_field"] == "gold_answer"
    for info in s4["files"].values():
        assert info["bare_gold_key_occurrences"] == 0
        assert info["gold_answer_occurrences"] >= 2

    gi = vsc.audit_grader_independence()
    assert gi["verifier_imports_dataset_builder"] is False
    assert gi["dataset_builder_imports_verifier"] is False
    assert gi["verifier_calls_eval_grader"] is False
    assert gi["verifier_forbidden_gold_key_accesses"] == []
    assert gi["verifier_uses_blind_tool_executor"] is True


def test_build_closure_report_all_denominators_pass():
    rep = vsc.build_closure_report()
    assert rep["schema"] == vsc.SCHEMA_VERSION
    assert rep["owner_gold_accessed"] is False
    for model in ("h3_qat_4", "stock_bf16"):
        da = rep["models"][model]["denominator_audit"]
        assert da["all_passed"] is True, da["failed_checks"]
        assert da["n_checks"] >= 80
        ov = rep["models"][model]["slices"]["overall_120"]
        assert ov["v3a_item_level_false_conf_full_pool_unconditional"]["k"] == 0
        assert ov["v3a_item_level_false_conf_full_pool_unconditional"]["n"] == 120
        assert ov["v3a_item_level_false_conf_full_pool_conditional_confirmed"]["k"] == 0
        assert 100 <= ov["v3a_item_level_false_conf_full_pool_conditional_confirmed"]["n"] <= 120
