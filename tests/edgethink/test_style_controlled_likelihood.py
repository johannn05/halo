"""CPU unit tests for Wave 2 Item C (held) style-controlled predictive likelihood suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import run_style_controlled_likelihood as sc  # noqa: E402
from evaluation.gemma4_tokenizer import LocalGemma4Tokenizer  # noqa: E402


def test_build_60_corpus_and_zero_dev_math_overlap(tmp_path: Path) -> None:
    out = tmp_path / "style_60.jsonl"
    info = sc.build_corpus_file(out)
    assert info["n_problems"] == 60
    assert info["n_style_b_pairs"] == 20
    assert info["dev_math_13gram_overlaps"] == 0
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len({r["id"] for r in rows}) == 60
    assert len({r["domain"] for r in rows}) == 6


def test_masks_strictly_separate_full_equation_and_boxed_answer() -> None:
    tok = LocalGemma4Tokenizer.from_pretrained(local_files_only=True)
    tmpl = sc.TEMPLATE_PATH.read_text(encoding="utf-8")
    items = sc._build_60_independent_math_items()
    for item in items[:6]:
        m_a = sc.compute_style_masks(tok, item["problem"], item["style_a"], tmpl)
        assert len(m_a["full_solution_positions"]) > len(m_a["equation_positions"]) > 0
        assert len(m_a["final_answer_positions"]) > 0
        assert set(m_a["equation_positions"]).issubset(set(m_a["full_solution_positions"]))
        assert set(m_a["final_answer_positions"]).issubset(set(m_a["full_solution_positions"]))
        assert 0 not in m_a["full_solution_positions"]  # BOS never scored
        if item["style_b"] is not None:
            m_b = sc.compute_style_masks(tok, item["problem"], item["style_b"], tmpl)
            assert len(m_b["final_answer_positions"]) > 0
            assert set(m_b["final_answer_positions"]).issubset(set(m_b["full_solution_positions"]))


def test_plan_fits_17m_and_78c_cap_for_both_6_and_7_models() -> None:
    p7 = sc.plan_run(include_g0=True, g0_repo_id="johannn05/edgethink-g0-cont1-packed")
    assert p7["models_count"] == 7
    assert p7["worst_case_cost_usd"] <= 0.78
    assert p7["fits_17m_budget"] is True
    assert p7["per_model_canary_enabled"] is True

    p6 = sc.plan_run(include_g0=False)
    assert p6["models_count"] == 6
    assert p6["worst_case_cost_usd"] <= 0.78
    assert p6["fits_17m_budget"] is True


def test_analyze_results_computes_bpt_and_canary_units(tmp_path: Path) -> None:
    mock_m = {
        "model_id": "h3_qat_4",
        "label": "H3-QAT-4",
        "serialized_bytes": 5914469108,
        "canary": {"passed": True, "max_diff_1_vs_5_nats": 0.0, "max_prefix_diff_nats": 0.00693147},
        "style_a_aggregate": {"full_solution": {"bpt": 0.45}, "equation_tokens": {"bpt": 0.30}, "final_answer_tokens": {"bpt": 0.15}},
        "style_a_subset20_aggregate": {"full_solution": {"bpt": 0.44}},
        "style_b_aggregate": {"full_solution": {"bpt": 0.49}},
    }
    (tmp_path / "model_h3_qat_4.json").write_text(json.dumps(mock_m), encoding="utf-8")
    out = tmp_path / "summary.json"
    res = sc.analyze_results(tmp_path, out)
    assert res["models_scored"] == 1
    assert res["models"]["h3_qat_4"]["canary_max_prefix_diff_bpt"] == pytest.approx(0.01, abs=1e-4)
    assert res["models"]["h3_qat_4"]["style_gap_b_minus_a_bpt"] == pytest.approx(0.05, abs=1e-6)
