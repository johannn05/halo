"""CPU unit tests for owner-only public-vs-archived evaluation equivalence verification
and nested local sealed directory layout resolution.

Uses synthetic in-memory / tmp_path fixtures ONLY; never touches real sealed references.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import reproduce_eval as repro  # noqa: E402
import sealed_eval_runner as sealed  # noqa: E402
import verify_public_vs_archived_eval as equiv  # noqa: E402
from evaluation.gemma4_tokenizer import render_chat_template  # noqa: E402
from evaluation.prompting import math_messages  # noqa: E402

pytestmark = pytest.mark.cpu

_MINI_TEMPLATE = (
    "{{ bos_token }}"
    "{% if enable_thinking %}<|turn>system\n<|think|>\n<turn|>\n{% endif %}"
    "{% for m in messages %}<|turn>{{ m['role'] }}\n{{ m['content'] }}<turn|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|turn>model\n{% endif %}"
)


def _write_synthetic_arm(
    run_dir: Path,
    arm_id: str,
    *,
    items: list[dict],
    template_text: str,
    token_counter,
    model_sha: str,
    swap_order: bool = False,
    token_shift: int = 0,
    bad_suite_sha: bool = False,
) -> dict:
    arm_dir = run_dir / arm_id
    arm_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in (0, 1, 2):
        for idx, it in enumerate(items):
            target_idx = (len(items) - 1 - idx) if swap_order else idx
            rendered = render_chat_template(
                template_text, math_messages(it["problem"]), add_generation_prompt=True, enable_thinking=True
            )
            ptok = token_counter(rendered) + (token_shift if idx == 0 else 0)
            rows.append(
                {
                    "id": it["id"],
                    "suite": "math500",
                    "arm_id": arm_id,
                    "seed": seed,
                    "request_seed": seed * 1_000_003 + target_idx,
                    "text": "SECRET_COMPLETION_MUST_NEVER_APPEAR",
                    "prompt_tokens": ptok,
                    "num_tokens": 12,
                    "strict_correct": True,
                }
            )
    comp_path = arm_dir / "completions.jsonl"
    comp_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    comp_sha = hashlib.sha256(comp_path.read_bytes()).hexdigest()

    m5_spec = repro.PUBLIC_MATH590_SUITES["math500"]
    suite_manifest = {
        "math500": {
            "n_items": m5_spec["n_items"],
            "repo_id": m5_spec["repo_id"],
            "revision": m5_spec["revision"],
            "source": f"hf://{m5_spec['repo_id']}@{m5_spec['revision']}/{m5_spec['hub_filename']}",
            "sha256": ("0" * 64) if bad_suite_sha else m5_spec["expected_sha256"],
            "sha256_verified": not bad_suite_sha,
        }
    }
    (arm_dir / "summary.json").write_text(
        json.dumps(
            {
                "arm_id": arm_id,
                "completions_sha256": comp_sha,
                "digest_verification": {"model_safetensors_sha256": model_sha, "verified": True},
            }
        ),
        encoding="utf-8",
    )
    (arm_dir / "sealed_eval_summary.json").write_text(
        json.dumps(
            {
                "serving_image": repro.DEFAULT_CONTAINER_IMAGE,
                "frozen_decoding": sealed.FROZEN_DECODING,
                "suite_manifest": suite_manifest,
            }
        ),
        encoding="utf-8",
    )
    return {"completions_sha256": comp_sha, "n_rows": len(rows)}


def test_resolve_local_sealed_file_supports_flat_nested_and_parquet(tmp_path):
    # 1. Nested build_dataset_splits.py layout under reference/datasets/math500/test.jsonl
    ref_root = tmp_path / "reference"
    m5_path = ref_root / "datasets" / "math500" / "test.jsonl"
    m5_path.parent.mkdir(parents=True)
    m5_path.write_text(json.dumps({"unique_id": "0", "problem": "1+1", "answer": "2"}) + "\n", encoding="utf-8")

    # Works when passed either reference OR reference/datasets
    fp_root, rel_root = sealed.resolve_local_sealed_file(ref_root, "math500", sealed.SEALED_SUITES["math500"])
    fp_ds, rel_ds = sealed.resolve_local_sealed_file(ref_root / "datasets", "math500", sealed.SEALED_SUITES["math500"])
    assert fp_root == m5_path and rel_root == "datasets/math500/test.jsonl"
    assert fp_ds == m5_path and rel_ds == "math500/test.jsonl"

    # 2. Nested parquet for AIME via pyarrow
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    aime_path = ref_root / "datasets" / "aime_2024" / "data" / "train-00000-of-00001.parquet"
    aime_path.parent.mkdir(parents=True)
    tbl = pa.Table.from_pylist([{"id": str(i), "problem": f"P{i}", "answer": str(i)} for i in range(30)])
    pq.write_table(tbl, aime_path)

    items, manifest = sealed.load_sealed_suites(
        sealed_ok=True,
        suites=("aime_2024",),
        local_sealed_dir=ref_root,
        download_hub=False,
        verify_hashes=False,
    )
    assert len(items) == 30
    assert manifest["aime_2024"]["source"] == "local://datasets/aime_2024/data/train-00000-of-00001.parquet"

    # 3. Legacy flat JSONL layout still supported
    flat_dir = tmp_path / "flat"
    flat_dir.mkdir()
    flat_m5 = flat_dir / "math500.jsonl"
    flat_m5.write_text(json.dumps({"unique_id": "0", "problem": "1+1", "answer": "2"}) + "\n", encoding="utf-8")
    fp_flat, rel_flat = sealed.resolve_local_sealed_file(flat_dir, "math500", sealed.SEALED_SUITES["math500"])
    assert fp_flat == flat_m5 and rel_flat == "math500.jsonl"


def test_static_protocol_only_matches_code_contract_and_keeps_equivalence_false():
    report = equiv.run_verification(
        suites=("math500", "aime_2024", "aime_2025", "aime_2026"),
        owner_sealed_ok=False,
        archived_sealed_dir=None,
    )
    assert report["owner_sealed_accessed"] is False
    assert report["dataset_spec_comparison"]["all_match"] is True
    assert report["decoding_settings_comparison"]["all_match"] is True
    assert report["decoding_settings_comparison"]["public_supports_3_seeds"] is True
    assert report["seed_mapping_comparison"]["all_match"] is True
    assert report["scoring_semantics_comparison"]["all_match"] is True
    assert report["protocol_equivalence_established"] is False


def test_refuses_archived_dirs_without_owner_sealed_ok(tmp_path):
    with pytest.raises(RuntimeError, match="--owner-sealed-ok"):
        equiv.run_verification(suites=("math500",), owner_sealed_ok=False, archived_sealed_dir=tmp_path)
    with pytest.raises(RuntimeError, match="--owner-sealed-ok"):
        equiv.run_verification(suites=("math500",), owner_sealed_ok=False, archived_sealed_dir=None, archived_run_dir=tmp_path)


def test_dataset_copy_alone_does_not_establish_historical_run_equivalence(tmp_path):
    tmpl = tmp_path / "chat_template.jinja"
    tmpl.write_text(_MINI_TEMPLATE, encoding="utf-8")
    pub_items = [
        {"id": "math500:0", "suite": "math500", "problem": "Compute 2+2.", "_raw_problem": "Compute 2+2.", "answer": "4"},
        {"id": "math500:1", "suite": "math500", "problem": "Compute 3+3.", "_raw_problem": "Compute 3+3.", "answer": "6"},
    ]
    report = equiv.run_verification(
        suites=("math500",),
        owner_sealed_ok=True,
        archived_sealed_dir=tmp_path,
        archived_run_dir=None,
        chat_template_file=tmpl,
        public_loader=lambda **kw: (pub_items, {"math500": {"sha256": "a" * 64}}),
        archived_loader=lambda **kw: (list(pub_items), {"math500": {"sha256": "a" * 64, "source": "local://datasets/math500/test.jsonl"}}),
    )
    assert report["item_and_prompt_comparison"]["all_items_and_prompts_identical"] is True
    assert report["historical_run_provenance_comparison"]["status"] == "NOT_RUN_MISSING_ARCHIVED_RUN_DIR"
    # Non-circular safeguard: two identical dataset copies alone must NOT claim historical equivalence
    assert report["protocol_equivalence_established"] is False


def test_historical_run_provenance_verification_pass_and_mismatch_detection(tmp_path):
    tmpl = tmp_path / "chat_template.jinja"
    tmpl.write_text(_MINI_TEMPLATE, encoding="utf-8")
    counter = lambda text: len(text.split())  # noqa: E731
    pub_items = [
        {"id": "math500:u0", "suite": "math500", "problem": "SECRET_PROMPT_ALPHA", "_raw_problem": "SECRET_PROMPT_ALPHA", "answer": "SECRET_GOLD_42"},
        {"id": "math500:u1", "suite": "math500", "problem": "SECRET_PROMPT_BETA extra", "_raw_problem": "SECRET_PROMPT_BETA extra", "answer": "SECRET_GOLD_99"},
    ]

    # Build clean synthetic archived run directory for h3_qat_4 and stock_bf16
    good_run = tmp_path / "good_run"
    verif = {
        "h3_qat_4": _write_synthetic_arm(
            good_run, "h3_qat_4", items=pub_items, template_text=_MINI_TEMPLATE,
            token_counter=counter, model_sha=repro.DEFAULT_TRAINED_SAFETENSORS_SHA256,
        ),
        "stock_bf16": _write_synthetic_arm(
            good_run, "stock_bf16", items=pub_items, template_text=_MINI_TEMPLATE,
            token_counter=counter, model_sha=sealed.STOCK_BF16_SAFETENSORS_SHA256,
        ),
    }
    san_path = tmp_path / "sanitized.json"
    san_path.write_text(json.dumps({"verification": verif}), encoding="utf-8")

    passed = equiv.run_verification(
        suites=("math500",),
        owner_sealed_ok=True,
        archived_sealed_dir=tmp_path,
        archived_run_dir=good_run,
        chat_template_file=tmpl,
        public_loader=lambda **kw: (pub_items, {"math500": {"sha256": "a" * 64}}),
        archived_loader=lambda **kw: (list(pub_items), {"math500": {"sha256": "a" * 64, "source": "local://datasets/math500/test.jsonl"}}),
        token_counter=counter,
        sanitized_summary_path=san_path,
    )
    assert passed["protocol_equivalence_established"] is True
    assert passed["historical_run_provenance_comparison"]["historical_run_provenance_verified"] is True
    for arm_id in ("h3_qat_4", "stock_bf16"):
        arm_rep = passed["historical_run_provenance_comparison"]["arms"][arm_id]
        assert arm_rep["completions_sha256_matches_sanitized_log"] is True
        assert arm_rep["model_safetensors_sha256_match"] is True
        assert arm_rep["per_seed"]["0"]["position_id_matches"] == 2
        assert arm_rep["per_seed"]["0"]["prompt_tokens_exact_matches"] == 2
        assert arm_rep["per_seed"]["0"]["max_abs_prompt_token_diff"] == 0
    # Strict privacy check: zero prompt text, gold, item IDs, or completion text in JSON output
    blob = json.dumps(passed)
    for forbidden in ("SECRET_PROMPT_ALPHA", "SECRET_PROMPT_BETA", "SECRET_GOLD_42", "SECRET_COMPLETION", "math500:u0"):
        assert forbidden not in blob

    # Mismatch A: swapped input-index ordering
    bad_order = tmp_path / "bad_order"
    _write_synthetic_arm(
        bad_order, "h3_qat_4", items=pub_items, template_text=_MINI_TEMPLATE,
        token_counter=counter, model_sha=repro.DEFAULT_TRAINED_SAFETENSORS_SHA256, swap_order=True,
    )
    _write_synthetic_arm(
        bad_order, "stock_bf16", items=pub_items, template_text=_MINI_TEMPLATE,
        token_counter=counter, model_sha=sealed.STOCK_BF16_SAFETENSORS_SHA256,
    )
    rep_order = equiv.run_verification(
        suites=("math500",), owner_sealed_ok=True, archived_sealed_dir=None, archived_run_dir=bad_order,
        chat_template_file=tmpl, public_loader=lambda **kw: (pub_items, {}), token_counter=counter, sanitized_summary_path=None,
    )
    assert rep_order["protocol_equivalence_established"] is False
    assert rep_order["historical_run_provenance_comparison"]["arms"]["h3_qat_4"]["per_seed"]["0"]["position_id_mismatches"] == 2

    # Mismatch B: prompt token shift (+1)
    bad_tok = tmp_path / "bad_tok"
    _write_synthetic_arm(
        bad_tok, "h3_qat_4", items=pub_items, template_text=_MINI_TEMPLATE,
        token_counter=counter, model_sha=repro.DEFAULT_TRAINED_SAFETENSORS_SHA256, token_shift=1,
    )
    _write_synthetic_arm(
        bad_tok, "stock_bf16", items=pub_items, template_text=_MINI_TEMPLATE,
        token_counter=counter, model_sha=sealed.STOCK_BF16_SAFETENSORS_SHA256,
    )
    rep_tok = equiv.run_verification(
        suites=("math500",), owner_sealed_ok=True, archived_sealed_dir=None, archived_run_dir=bad_tok,
        chat_template_file=tmpl, public_loader=lambda **kw: (pub_items, {}), token_counter=counter, sanitized_summary_path=None,
    )
    assert rep_tok["protocol_equivalence_established"] is False
    assert rep_tok["historical_run_provenance_comparison"]["arms"]["h3_qat_4"]["per_seed"]["0"]["prompt_tokens_mismatches"] == 1
    assert rep_tok["historical_run_provenance_comparison"]["arms"]["h3_qat_4"]["per_seed"]["0"]["max_abs_prompt_token_diff"] == 1

    # Mismatch C: bad suite_manifest SHA-256
    bad_sha = tmp_path / "bad_sha"
    _write_synthetic_arm(
        bad_sha, "h3_qat_4", items=pub_items, template_text=_MINI_TEMPLATE,
        token_counter=counter, model_sha=repro.DEFAULT_TRAINED_SAFETENSORS_SHA256, bad_suite_sha=True,
    )
    _write_synthetic_arm(
        bad_sha, "stock_bf16", items=pub_items, template_text=_MINI_TEMPLATE,
        token_counter=counter, model_sha=sealed.STOCK_BF16_SAFETENSORS_SHA256,
    )
    rep_sha = equiv.run_verification(
        suites=("math500",), owner_sealed_ok=True, archived_sealed_dir=None, archived_run_dir=bad_sha,
        chat_template_file=tmpl, public_loader=lambda **kw: (pub_items, {}), token_counter=counter, sanitized_summary_path=None,
    )
    assert rep_sha["protocol_equivalence_established"] is False
    assert rep_sha["historical_run_provenance_comparison"]["arms"]["h3_qat_4"]["recorded_suite_manifest"]["all_match"] is False
