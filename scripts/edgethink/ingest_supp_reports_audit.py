"""Read-only owner-scored aggregate JSON ingestion and completeness auditor ($0.00 CPU).

Ingests exclusively aggregate reports from ``../edgethink_supp_reports`` without touching
owner gold, sealed benchmarks, or raw completions, verifies schema/leakage/arithmetic
invariants, and reports exact present vs. missing diagnostic JSON completeness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORTS_DIR = REPO_ROOT.parent / "edgethink_supp_reports"
DEFAULT_OUT_JSON = REPO_ROOT / "logs" / "supp_reports_ingestion_audit.json"

FORBIDDEN_PATH_TOKENS = ("owner", "sealed", "gold", "reference")
FORBIDDEN_CONTENT_KEYS = frozenset({"gold", "gold_answer", "reference_solution", "prompt", "question", "problem"})

REQUIRED_CORE_REPORTS: tuple[tuple[str, str], ...] = (
    ("final300_owner_verifier_and_trigger_diagnostics.json", "edgethink.plan_b_owner_verifier_and_trigger_diagnostics.v1"),
    ("s1_scored_h3_qat_4.json", "edgethink.live_conditional_scored.v2"),
    ("s1_scored_google_w4_qat.json", "edgethink.live_conditional_scored.v2"),
    ("s1_scored_stock_bf16.json", "edgethink.live_conditional_scored.v2"),
    ("s1_paired_contrasts_h3_qat_4.json", "edgethink.s1_paired_contrasts.v1"),
    ("s1r_scored_h3_qat_4_paired.json", "edgethink.live_conditional_scored.v2"),
    ("s1r_scored_google_w4_qat_mrv.json", "edgethink.live_conditional_scored.v2"),
    ("s1r_scored_stock_bf16_mrv.json", "edgethink.live_conditional_scored.v2"),
    ("s1r_paired_contrasts_h3_qat_4.json", "edgethink.s1_paired_contrasts.v1"),
    ("s2_mmlu_pro_700_scored_h3_qat_4.json", "edgethink.gi2_mmlu_pro_report.v2"),
    ("s2_mmlu_pro_700_scored_google_w4_qat.json", "edgethink.gi2_mmlu_pro_report.v2"),
    ("s2_mmlu_pro_700_scored_stock_bf16.json", "edgethink.gi2_mmlu_pro_report.v2"),
    ("s2_calibration_diag_h3_qat_4.json", "edgethink.s2_calibration_diagnostics.v1"),
    ("s4_advmath_200_scored_h3_qat_4.json", "edgethink.s4_advmath_200_report.v1"),
    ("s4_advmath_200_scored_google_w4_qat.json", "edgethink.s4_advmath_200_report.v1"),
    ("s4_advmath_200_scored_stock_bf16.json", "edgethink.s4_advmath_200_report.v1"),
    ("s5a_if_bfcl_scored_h3_qat_4.json", "edgethink.s5a_scored.v1"),
    ("s5a_if_bfcl_scored_google_w4_qat.json", "edgethink.s5a_scored.v1"),
    ("s5a_if_bfcl_scored_stock_bf16.json", "edgethink.s5a_scored.v1"),
)

REQUIRED_PENDING_OWNER_DIAGNOSTICS: tuple[tuple[str, str], ...] = (
    ("s2_calibration_diag_google_w4_qat.json", "edgethink.s2_calibration_diagnostics.v1"),
    ("s2_calibration_diag_stock_bf16.json", "edgethink.s2_calibration_diagnostics.v1"),
    ("s4_tqa_float_sensitivity_h3_qat_4.json", "edgethink.s4_tqa_float_sensitivity.v2"),
    ("s4_tqa_float_sensitivity_google_w4_qat.json", "edgethink.s4_tqa_float_sensitivity.v2"),
    ("s4_tqa_float_sensitivity_stock_bf16.json", "edgethink.s4_tqa_float_sensitivity.v2"),
)

OPTIONAL_DIAGNOSTICS: tuple[tuple[str, str], ...] = (
    ("s1_paired_contrasts_google_w4_qat.json", "edgethink.s1_paired_contrasts.v1"),
    ("s1_paired_contrasts_stock_bf16.json", "edgethink.s1_paired_contrasts.v1"),
)


def validate_aggregate_reports_dir(reports_dir: Path) -> Path:
    """Reject paths pointing to owner gold, sealed, or reference directories."""
    resolved = reports_dir.resolve()
    lowered_parts = [part.lower() for part in resolved.parts]
    for part in lowered_parts:
        if any(tok in part for tok in FORBIDDEN_PATH_TOKENS):
            raise ValueError(
                f"reports_dir {resolved} matches forbidden gold/sealed path segment {part!r}; "
                "refusing access to keep owner gold strictly isolated"
            )
    if not resolved.is_dir():
        raise FileNotFoundError(f"aggregate reports directory not found: {resolved}")
    return resolved


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_forbidden_keys(obj: Any, prefix: str = "") -> list[str]:
    """Recursively scan parsed JSON objects for forbidden raw gold or prompt keys."""
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_str = str(k)
            path_str = f"{prefix}.{key_str}" if prefix else key_str
            if key_str.lower() in FORBIDDEN_CONTENT_KEYS:
                hits.append(path_str)
            hits.extend(find_forbidden_keys(v, path_str))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(find_forbidden_keys(item, f"{prefix}[{idx}]"))
    return hits


def _extract_s1_summary(data: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "arm_id": data.get("arm_id"),
        "workload_provenance": data.get("workload_provenance"),
        "memory_mode": data.get("memory_mode"),
        "arms": {},
    }
    for arm_name, vals in (data.get("arms") or {}).items():
        if not isinstance(vals, Mapping):
            continue
        out["arms"][arm_name] = {
            "n_items": vals.get("n_items"),
            "strict_correct": vals.get("strict_correct"),
            "strict_accuracy": vals.get("strict_accuracy"),
            "actual_batch_wall_seconds": vals.get("actual_batch_wall_seconds"),
            "measured_gpu_seconds_per_correct": vals.get("measured_gpu_seconds_per_correct"),
            "total_measured_usd": vals.get("total_measured_usd"),
            "unique_generated_tokens": vals.get("unique_generated_tokens"),
            "mean_candidates_per_item": vals.get("mean_candidates_per_item"),
            "sandbox_calls": vals.get("sandbox_calls"),
            "sandbox_estimated_usd": vals.get("sandbox_estimated_usd"),
            "latency_p50_s": vals.get("latency_p50_s"),
            "latency_p95_s": vals.get("latency_p95_s"),
        }
    return out


def _extract_s2_summary(data: Mapping[str, Any]) -> dict[str, Any]:
    groups = data.get("primary_groups") or {}
    b14 = groups.get("balanced_14_overall") or {}
    nat = groups.get("natural_distribution_reweighted_overall") or {}
    q5 = groups.get("quant_stem_5") or {}
    f6 = groups.get("factual_non_stem_6") or {}
    return {
        "n_items": data.get("n_items"),
        "missing_confidence_k1_count": data.get("missing_confidence_k1_count"),
        "k1_calibration": data.get("k1_calibration"),
        "balanced_14_overall": {
            "k1_standalone": b14.get("k1_standalone"),
            "k3_majority": b14.get("k3_majority"),
            "k3_shortest_valid": b14.get("k3_shortest_valid"),
            "k3_confidence": b14.get("k3_confidence"),
            "adaptive_core": b14.get("adaptive_core"),
            "adaptive_length_routing": b14.get("adaptive_length_routing"),
            "oracle_pass_at_3": b14.get("oracle_pass_at_3"),
            "total_oracle_headroom_pp": b14.get("total_oracle_headroom_pp"),
            "remaining_headroom_above_k3_maj_pp": b14.get("remaining_headroom_above_k3_maj_pp"),
        },
        "natural_reweighted": {
            "k1_standalone": nat.get("k1_standalone"),
            "k3_confidence": nat.get("k3_confidence"),
            "adaptive_core": nat.get("adaptive_core"),
        },
        "quant_stem_5_k1": q5.get("k1_standalone"),
        "factual_non_stem_6_k1": f6.get("k1_standalone"),
        "matched_random_500seed": data.get("matched_random_500seed"),
    }


def _extract_s4_summary(data: Mapping[str, Any]) -> dict[str, Any]:
    ov = data.get("overall_200") or {}
    subs = data.get("by_subset") or {}
    return {
        "n_items": data.get("n_items"),
        "overall_200": {
            "standalone_k1_strict": ov.get("standalone_k1_strict"),
            "standalone_k1_exact_no_tqa_tol": ov.get("standalone_k1_exact_no_tqa_tol"),
            "standalone_k1_relaxed": ov.get("standalone_k1_relaxed"),
            "standalone_format_gap_pp": ov.get("standalone_format_gap_pp"),
            "frozen_balanced_core_strict": ov.get("frozen_balanced_core_strict"),
            "adaptive_confidence_strict": ov.get("adaptive_confidence_strict"),
            "uniform_k3_majority_strict": ov.get("uniform_k3_majority_strict"),
            "uniform_k5_majority_strict": ov.get("uniform_k5_majority_strict"),
            "uniform_k5_majority_relaxed": ov.get("uniform_k5_majority_relaxed"),
            "uniform_k5_confidence_strict": ov.get("uniform_k5_confidence_strict"),
            "oracle_pass_at_3_strict": ov.get("oracle_pass_at_3_strict"),
            "oracle_pass_at_5_strict": ov.get("oracle_pass_at_5_strict"),
            "oracle_pass_at_5_relaxed": ov.get("oracle_pass_at_5_relaxed"),
            "paired_contrasts": ov.get("paired_contrasts"),
        },
        "by_subset_k1_k5_relaxed": {
            sub_k: {
                "n": sub_v.get("n"),
                "standalone_k1_strict": sub_v.get("standalone_k1_strict"),
                "standalone_k1_relaxed": sub_v.get("standalone_k1_relaxed"),
                "uniform_k5_majority_strict": sub_v.get("uniform_k5_majority_strict"),
                "uniform_k5_majority_relaxed": sub_v.get("uniform_k5_majority_relaxed"),
            }
            for sub_k, sub_v in subs.items()
            if isinstance(sub_v, Mapping)
        },
    }


def _extract_s5a_summary(data: Mapping[str, Any]) -> dict[str, Any]:
    modes_out: dict[str, Any] = {}
    for mode_name, vals in (data.get("modes") or {}).items():
        if not isinstance(vals, Mapping):
            continue
        ifeval = vals.get("ifeval") or {}
        bfcl = vals.get("bfcl_single_turn") or {}
        modes_out[mode_name] = {
            "ifeval_prompt_strict_accuracy": ifeval.get("prompt_strict_accuracy"),
            "ifeval_instruction_level_accuracy": ifeval.get("instruction_level_accuracy"),
            "ifeval_rescued_vs_standalone": ifeval.get("rescued_vs_standalone"),
            "ifeval_regressed_vs_standalone": ifeval.get("regressed_vs_standalone"),
            "bfcl_overall_accuracy": bfcl.get("overall_accuracy"),
            "bfcl_call_accuracy": bfcl.get("call_accuracy"),
            "bfcl_irrelevance_accuracy": bfcl.get("irrelevance_accuracy"),
            "bfcl_reported_native_format_rate_bug": bfcl.get("native_format_rate"),
            "bfcl_rescued_vs_standalone": bfcl.get("rescued_vs_standalone"),
            "bfcl_regressed_vs_standalone": bfcl.get("regressed_vs_standalone"),
        }
    return {"n_ifeval": data.get("n_ifeval"), "n_bfcl": data.get("n_bfcl"), "modes": modes_out}


def _verify_invariants(loaded: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def _add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Zero gold exposure flag across all reports that carry it
    bad_gold = [fn for fn, doc in loaded.items() if doc.get("gold_or_prompts_exposed") is True]
    _add("zero_gold_or_prompts_exposed_flags", not bad_gold, f"bad={bad_gold}")

    # 2. S1 / S1-R n_items == 240 on every arm
    s1_bad_n: list[str] = []
    for fn, doc in loaded.items():
        if fn.startswith(("s1_scored_", "s1r_scored_")):
            for arm_name, vals in (doc.get("arms") or {}).items():
                if vals.get("n_items") != 240:
                    s1_bad_n.append(f"{fn}:{arm_name}={vals.get('n_items')}")
    _add("s1_and_s1r_n_items_240", not s1_bad_n, f"mismatches={s1_bad_n}")

    # 3. S1-R paired contrast arithmetic consistency
    s1r_pair = loaded.get("s1r_paired_contrasts_h3_qat_4.json")
    if s1r_pair:
        ov = (s1r_pair.get("contrasts") or {}).get("live_balanced_verified_vs_live_matched_random_verified", {}).get("overall", {})
        delta_ok = abs((ov.get("acc_b", 0.0) - ov.get("acc_a", 0.0)) * 100.0 - ov.get("delta_pp", -999.0)) <= 0.02
        net_ok = (ov.get("b_rescues_over_a", 0) - ov.get("b_regressions_vs_a", 0)) == ov.get("net_b_minus_a")
        _add("s1r_h3_paired_contrast_arithmetic", delta_ok and net_ok, f"delta_ok={delta_ok}, net_ok={net_ok}")

    # 4. S2 n_items == 700 and calibration valid+missing == 700
    s2_bad: list[str] = []
    for fn, doc in loaded.items():
        if fn.startswith("s2_mmlu_pro_700_scored_"):
            if doc.get("n_items") != 700:
                s2_bad.append(f"{fn}:n={doc.get('n_items')}")
            valid_n = (doc.get("k1_calibration") or {}).get("n", 0)
            miss_n = doc.get("missing_confidence_k1_count", 0)
            if valid_n + miss_n != 700:
                s2_bad.append(f"{fn}:valid+miss={valid_n}+{miss_n}")
    _add("s2_n_items_and_valid_plus_missing_700", not s2_bad, f"mismatches={s2_bad}")

    # 5. S2 calibration diagnostics algebraic saturation identity
    for fn, doc in loaded.items():
        if fn.startswith("s2_calibration_diag_"):
            tot = int(doc.get("c0_valid_n", 0)) + int(doc.get("c0_missing_n", 0))
            err_id = abs((1.0 - float(doc.get("c0_valid_accuracy", 0.0))) - float(doc.get("c0_valid_error_rate_equals_saturated_ece_brier", -1.0)))
            _add(f"{fn}_saturation_identity", tot == 700 and err_id <= 1e-3, f"tot={tot}, err_diff={err_id:.6f}")

    # 6. S4 n_items == 200 and subset sum == 200
    s4_bad: list[str] = []
    for fn, doc in loaded.items():
        if fn.startswith("s4_advmath_200_scored_"):
            sub_sum = sum(int(v.get("n", 0)) for v in (doc.get("by_subset") or {}).values() if isinstance(v, Mapping))
            if doc.get("n_items") != 200 or sub_sum != 200:
                s4_bad.append(f"{fn}:n={doc.get('n_items')},sub_sum={sub_sum}")
    _add("s4_n_items_and_subset_sum_200", not s4_bad, f"mismatches={s4_bad}")

    # 7. S5a n_ifeval == 327 and n_bfcl == 300
    s5a_bad: list[str] = []
    for fn, doc in loaded.items():
        if fn.startswith("s5a_if_bfcl_scored_"):
            if doc.get("n_ifeval") != 327 or doc.get("n_bfcl") != 300:
                s5a_bad.append(f"{fn}:if={doc.get('n_ifeval')},bfcl={doc.get('n_bfcl')}")
    _add("s5a_n_ifeval_327_and_bfcl_300", not s5a_bad, f"mismatches={s5a_bad}")

    return checks


def ingest_and_audit(reports_dir: Path) -> dict[str, Any]:
    """Ingest all available aggregate JSONs from ``reports_dir`` and verify completeness."""
    safe_dir = validate_aggregate_reports_dir(reports_dir)
    expected_map: dict[str, tuple[str, str]] = {}
    for fn, schema in REQUIRED_CORE_REPORTS:
        expected_map[fn] = ("required_core", schema)
    for fn, schema in REQUIRED_PENDING_OWNER_DIAGNOSTICS:
        expected_map[fn] = ("required_diagnostic_addendum", schema)
    for fn, schema in OPTIONAL_DIAGNOSTICS:
        expected_map[fn] = ("optional_diagnostic", schema)

    present_files = sorted(p.name for p in safe_dir.glob("*.json"))
    inventory: dict[str, dict[str, Any]] = {}
    loaded: dict[str, dict[str, Any]] = {}
    schema_mismatches: list[dict[str, Any]] = []
    leakage_hits: dict[str, list[str]] = {}

    for fn in present_files:
        path = safe_dir / fn
        doc = json.loads(path.read_text(encoding="utf-8"))
        loaded[fn] = doc
        got_schema = doc.get("schema")
        tier, exp_schema = expected_map.get(fn, ("unexpected", ""))
        schema_ok = (not exp_schema) or (got_schema == exp_schema)
        if not schema_ok:
            schema_mismatches.append({"file": fn, "expected": exp_schema, "got": got_schema})
        bad_keys = find_forbidden_keys(doc)
        if bad_keys:
            leakage_hits[fn] = bad_keys
        inventory[fn] = {
            "tier": tier,
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
            "schema": got_schema,
            "schema_ok": schema_ok,
            "gold_or_prompts_exposed": doc.get("gold_or_prompts_exposed"),
            "forbidden_key_hits": bad_keys,
        }

    missing_core = [fn for fn, _ in REQUIRED_CORE_REPORTS if fn not in loaded]
    missing_diag = [fn for fn, _ in REQUIRED_PENDING_OWNER_DIAGNOSTICS if fn not in loaded]
    missing_optional = [fn for fn, _ in OPTIONAL_DIAGNOSTICS if fn not in loaded]
    unexpected = [fn for fn in present_files if fn not in expected_map]

    invariants = _verify_invariants(loaded)
    ingested: dict[str, Any] = {
        "final300_verifier_diagnostics": loaded.get("final300_owner_verifier_and_trigger_diagnostics.json", {}).get(
            "verifier_error_concentration"
        ),
        "s1": {
            m: _extract_s1_summary(loaded[f"s1_scored_{m}.json"])
            for m in ("h3_qat_4", "google_w4_qat", "stock_bf16")
            if f"s1_scored_{m}.json" in loaded
        },
        "s1_paired_contrasts": {
            fn: loaded[fn].get("contrasts")
            for fn in sorted(loaded)
            if fn.startswith("s1_paired_contrasts_")
        },
        "s1r": {
            k: _extract_s1_summary(loaded[fn])
            for k, fn in (
                ("h3_qat_4_paired", "s1r_scored_h3_qat_4_paired.json"),
                ("google_w4_qat_mrv", "s1r_scored_google_w4_qat_mrv.json"),
                ("stock_bf16_mrv", "s1r_scored_stock_bf16_mrv.json"),
            )
            if fn in loaded
        },
        "s1r_paired_contrasts": {
            fn: loaded[fn].get("contrasts")
            for fn in sorted(loaded)
            if fn.startswith("s1r_paired_contrasts_")
        },
        "s2": {
            m: _extract_s2_summary(loaded[f"s2_mmlu_pro_700_scored_{m}.json"])
            for m in ("h3_qat_4", "google_w4_qat", "stock_bf16")
            if f"s2_mmlu_pro_700_scored_{m}.json" in loaded
        },
        "s2_calibration_diag": {
            m: loaded[f"s2_calibration_diag_{m}.json"]
            for m in ("h3_qat_4", "google_w4_qat", "stock_bf16")
            if f"s2_calibration_diag_{m}.json" in loaded
        },
        "s4": {
            m: _extract_s4_summary(loaded[f"s4_advmath_200_scored_{m}.json"])
            for m in ("h3_qat_4", "google_w4_qat", "stock_bf16")
            if f"s4_advmath_200_scored_{m}.json" in loaded
        },
        "s4_tqa_float_sensitivity": {
            m: loaded[f"s4_tqa_float_sensitivity_{m}.json"]
            for m in ("h3_qat_4", "google_w4_qat", "stock_bf16")
            if f"s4_tqa_float_sensitivity_{m}.json" in loaded
        },
        "s5a": {
            m: _extract_s5a_summary(loaded[f"s5a_if_bfcl_scored_{m}.json"])
            for m in ("h3_qat_4", "google_w4_qat", "stock_bf16")
            if f"s5a_if_bfcl_scored_{m}.json" in loaded
        },
    }

    return {
        "schema": "edgethink.supp_reports_ingestion_audit.v1",
        "owner_gold_accessed": False,
        "reports_dir_name": safe_dir.name,
        "completeness": {
            "present_json_count": len(present_files),
            "required_core_present": len(REQUIRED_CORE_REPORTS) - len(missing_core),
            "required_core_total": len(REQUIRED_CORE_REPORTS),
            "required_core_complete": not missing_core,
            "missing_required_core": missing_core,
            "required_diagnostic_addendum_present": len(REQUIRED_PENDING_OWNER_DIAGNOSTICS) - len(missing_diag),
            "required_diagnostic_addendum_total": len(REQUIRED_PENDING_OWNER_DIAGNOSTICS),
            "required_diagnostic_addendum_complete": not missing_diag,
            "missing_required_diagnostic_addendum": missing_diag,
            "optional_missing": missing_optional,
            "unexpected_files": unexpected,
            "all_24_required_complete": (not missing_core) and (not missing_diag),
        },
        "integrity": {
            "zero_leakage_keys": not leakage_hits,
            "leakage_hits": leakage_hits,
            "schema_mismatches": schema_mismatches,
            "all_invariants_passed": all(c["passed"] for c in invariants),
            "invariants": invariants,
        },
        "file_inventory": inventory,
        "ingested_summaries": ingested,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = ingest_and_audit(args.reports_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    compact = {
        "schema": report["schema"],
        "owner_gold_accessed": report["owner_gold_accessed"],
        "completeness": report["completeness"],
        "integrity": report["integrity"],
        "out_json": str(args.out_json),
    }
    print(json.dumps(compact, indent=2), flush=True)
    ok = (
        report["integrity"]["zero_leakage_keys"]
        and not report["integrity"]["schema_mismatches"]
        and report["integrity"]["all_invariants_passed"]
        and report["completeness"]["required_core_complete"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
