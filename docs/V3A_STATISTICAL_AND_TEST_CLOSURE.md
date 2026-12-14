# Priority 3 — V3-A Statistical Closure, S4/S2 Owner Commands & Grader-Independence Audit

- **Schema:** `edgethink.v3a_statistical_closure.v1`
- **Generated (UTC):** `2026-12-11T10:29:07.656471+00:00`
- **Owner gold accessed:** `false`

## 1. S4 TheoremQA `KeyError: 'gold'` Verification & 5 Outstanding Owner Commands

- **Canonical S4 gold field verified:** `gold_answer`
- **Fix verified across `build_s4_advmath_holdout.py`, `s4_advmath_runner.py`, and `supp_reporting_audit_addendum.py`:** `True` (`0` remaining bare `['gold']` lookups in S4 code paths; `_extract_s4_gold_answer` validates `gold_answer` fail-loud).

### Paste-Ready Owner-Only Commands for the 5 Outstanding Aggregate Reports (`$0.00` CPU)

Run locally from the `halo-private` repository root (where `artifacts/supp_20261211/` and owner gold files live):

```powershell
$S2_GOLD = "..\edgethink_gi2_700_owner\gi2_mmlu_pro_700_owner_gold.jsonl"
$S4_GOLD = "..\edgethink_s4_advmath_owner\s4_advmath_200_owner_gold.jsonl"

# 1-2. Remaining S2 calibration diagnostics (google_w4_qat, stock_bf16)
foreach ($m in @("google_w4_qat", "stock_bf16")) {
  python scripts/edgethink/supp_reporting_audit_addendum.py score-s2-calibration `
    --owner-gold $S2_GOLD `
    --pool-jsonl "artifacts/supp_20261211/s2/$m/gi2_k3_$m.jsonl" `
    --model $m `
    --out-json "..\edgethink_supp_reports\s2_calibration_diag_$m.json"
}

# 3-5. S4 TheoremQA float safe-numeric sensitivity (all 3 models; uses canonical gold_answer)
foreach ($m in @("h3_qat_4", "google_w4_qat", "stock_bf16")) {
  python scripts/edgethink/supp_reporting_audit_addendum.py score-s4-tqa-audit `
    --owner-gold $S4_GOLD `
    --pool-jsonl "artifacts/supp_20261211/s4/$m/s4_k5_$m.jsonl" `
    --model $m `
    --out-json "..\edgethink_supp_reports\s4_tqa_float_sensitivity_$m.json"
}

# Re-verify 24/24 aggregate completeness (strictly aggregate-only, zero gold read):
python scripts/edgethink/ingest_supp_reports_audit.py
```

## 2. V3-A Item-Level Exact Confidence Bounds & Exact Paired Tests

| Model / Slice (n) | V2 Full-Pool FC Items (uncond 2s 95% CP) | V3-A Full-Pool FC Uncond (0/n: 2s / 1s UB) | V3-A Full-Pool FC Cond (0/n_conf: 2s / 1s UB) | Full-Pool FC McNemar p (Boot p) | Active BV FC (V2->V3-A, McNemar p) | Accuracy V2->V3-A (resc/regr, McNemar p) |
|---|---|---|---|---|---|---|
| `h3_qat_4` / `overall_120` (120) | 7/120 [2.38%, 11.65%] | 0/120 (<= 3.03% / 2.47%) | 0/107 (<= 3.39% / 2.76%) | p=0.015625 (boot=0.0020) | 5->0 (p=0.062500) | 110->110 (0/0, p=1.0000) |
| `h3_qat_4` / `targeted_combined_80` (80) | 7/80 [3.59%, 17.20%] | 0/80 (<= 4.51% / 3.68%) | 0/68 (<= 5.28% / 4.31%) | p=0.015625 (boot=0.0024) | 5->0 (p=0.062500) | 71->71 (0/0, p=1.0000) |
| `h3_qat_4` / `ph_strong_acid_base_mix_40` (40) | 6/40 [5.71%, 29.84%] | 0/40 (<= 8.81% / 7.22%) | 0/30 (<= 11.57% / 9.50%) | p=0.031250 (boot=0.0036) | 5->0 (p=0.062500) | 32->32 (0/0, p=1.0000) |
| `h3_qat_4` / `arith_geom_series_40` (40) | 1/40 [0.06%, 13.16%] | 0/40 (<= 8.81% / 7.22%) | 0/38 (<= 9.25% / 7.58%) | p=1.000000 (boot=0.7467) | 0->0 (p=1.000000) | 39->39 (0/0, p=1.0000) |
| `h3_qat_4` / `unaffected_control_40` (40) | 0/40 [0.00%, 8.81%] | 0/40 (<= 8.81% / 7.22%) | 0/39 (<= 9.03% / 7.39%) | p=1.000000 (boot=1.0000) | 0->0 (p=1.000000) | 39->39 (0/0, p=1.0000) |
| `stock_bf16` / `overall_120` (120) | 6/120 [1.86%, 10.57%] | 0/120 (<= 3.03% / 2.47%) | 0/111 (<= 3.27% / 2.66%) | p=0.031250 (boot=0.0048) | 4->0 (p=0.125000) | 113->116 (3/0, p=0.2500) |
| `stock_bf16` / `targeted_combined_80` (80) | 6/80 [2.80%, 15.61%] | 0/80 (<= 4.51% / 3.68%) | 0/71 (<= 5.06% / 4.13%) | p=0.031250 (boot=0.0040) | 4->0 (p=0.125000) | 73->76 (3/0, p=0.2500) |
| `stock_bf16` / `ph_strong_acid_base_mix_40` (40) | 6/40 [5.71%, 29.84%] | 0/40 (<= 8.81% / 7.22%) | 0/33 (<= 10.58% / 8.68%) | p=0.031250 (boot=0.0024) | 4->0 (p=0.125000) | 35->36 (1/0, p=1.0000) |
| `stock_bf16` / `arith_geom_series_40` (40) | 0/40 [0.00%, 8.81%] | 0/40 (<= 8.81% / 7.22%) | 0/38 (<= 9.25% / 7.58%) | p=1.000000 (boot=1.0000) | 0->0 (p=1.000000) | 38->40 (2/0, p=0.5000) |
| `stock_bf16` / `unaffected_control_40` (40) | 0/40 [0.00%, 8.81%] | 0/40 (<= 8.81% / 7.22%) | 0/40 (<= 8.81% / 7.22%) | p=1.000000 (boot=1.0000) | 0->0 (p=1.000000) | 40->40 (0/0, p=1.0000) |

## 3. Denominator Reconciliation Audit

- **`h3_qat_4`:** `95/95` denominator & resource-summary conservation checks PASSED (`all_passed=True`).
- **`stock_bf16`:** `96/96` denominator & resource-summary conservation checks PASSED (`all_passed=True`).

## 4. Grader-Independence & Family-Dependence Audit

- `verifier_v3.py` imports `build_v3a_validation_dataset.py`: `False`
- `build_v3a_validation_dataset.py` imports `verifier_v3.py`: `False`
- `verifier_v3.py` calls `grade_suite_item` / `answers_match`: `False`
- Forbidden gold-key reads inside `verifier_v3.py`: `0`
- Shared dimensionless unit parser (`wave_g_verify.answer_quantities`): `True`
- Shared 25 degC `Kw = 1e-14` charge-balance physics model: `True`

### Explicit Caveats

- Shared parsing utility: both verifier_v3.py and evaluation parsing rely on wave_g_verify.answer_quantities for dimensionless unit parsing.
- Common-mode template & physics coupling: build_v3a_validation_dataset.py generates fresh synthetic instances of the exact two targeted families (strong monoprotic acid/base pH at 25 C Kw=1e-14 and finite arithmetic/geometric/AG integer series) that verifier_v3.py was engineered to fix.
- Therefore V3-A validation establishes targeted-family soundness and zero regression on 40 unaffected controls, NOT independent broad-domain or real-world phrasing generalization.
- The 80 targeted V3-A validation items belong to only TWO synthetic problem families (40 strong acid/base pH mixtures + 40 finite arithmetic/geometric/AG series), plus 40 unaffected controls from 6 existing families.
- Standard binomial Clopper-Pearson bounds and McNemar tests treat items as conditionally independent draws within each slice, NOT as independent draws across arbitrary unseen STEM/math families.
- Observed 0/120 false confirmations overall still admits a 95% exact upper bound of 2.47% (one-sided) / 3.03% (two-sided); 0/80 targeted admits 3.68% (one-sided) / 4.51% (two-sided); 0/40 per family admits 7.22% (one-sided) / 8.81% (two-sided).
- Both V2 and V3-A metrics on this 120-item set are deterministic replay over identical K=3 candidate pools; live GPU serving latency under V3-A has NOT been measured.
- DENOMINATOR AUDIT FINDING (reconciled 100%): In v3a_validation_scored_*.json, false_final_confirmations_item_rate and false_final_confirmations_item_wilson_95ci use unconditional denominator n_items (120/80/40), whereas false_final_confirmations_item_zero_exact_upper95 uses the stricter conditional-on-confirmed-item denominator confirmed_final_unique_items (e.g. 107/68/30 for H3 full pool; 105/66/28 for H3 active BV) with two-sided Clopper-Pearson 1 - 0.025^(1/n_confirmed). Both unconditional and conditional exact Clopper-Pearson bounds (two-sided 95% and one-sided 95%) are reported explicitly here.

## 5. Full `tests/edgethink/` LF Clean-Checkout Test Inventory & Closure of All 9 Failures

Executed across all **`130` test files** on the integrated `work` branch in fresh LF-preserving clean clones (`git clone -c core.autocrlf=false --branch work --single-branch`, with byte-preserving `.gitattributes` pinning all 14 frozen manifest files; machine-readable inventory saved in `logs/lf_clean_checkout_test_inventory.json`):

- **Full 130-file pass at `585af3a4`:** `2,035 passed`, `1 failed`, `36 skipped`, `0 errors` (`129/130` files passing, wall time `575.97 s`; sole failure was a synthetic fixture `answer_type` typo in `test_mechanistic_error_audit.py`).
- **Delta clean-clone verification at `a9452f85` (only `test_mechanistic_error_audit.py` + `docs/CONSUMER_GPU_DEPLOYMENT_RUNBOOK.md` changed):** all `10` modified/previously-failing/runbook-adjacent test files passed in a fresh LF clean clone (`189 passed, 0 failed, 3 skipped`, including `test_mechanistic_error_audit.py` `3/3 passed` and `test_final300_freeze_and_safeguards.py` `4/4 passed`).
- **Final Integrated `work` Totals:** **`2,036 passed`**, **`0 failed`**, **`36 skipped`**, **`0 errors`** across **`130/130` test files**.
- **All Core & New EdgeThink Verification Suites (`100%` PASS, `0` failures):**
  - `tests/edgethink/test_unified_attribution_table.py`: `6 passed`
  - `tests/edgethink/test_post_training_attribution.py`: `5 passed`
  - `tests/edgethink/test_rtx5070_feasibility_audit.py`: `3 passed`
  - `tests/edgethink/test_adaptive_infer_cli.py`: `16 passed`
  - `tests/edgethink/test_v3a_statistical_closure.py`: `4 passed`
  - `tests/edgethink/test_consumer_gpu_smoke.py`: `9 passed`
  - `tests/edgethink/test_final300_freeze_and_safeguards.py`: `4 passed` (all 14 frozen hashes verified byte-for-byte)
  - `tests/edgethink/test_verifier_v3.py`: `8 passed`
  - `tests/edgethink/test_supp_reporting_audit_addendum.py`: `5 passed`
  - `tests/edgethink/test_edgethink_live_runner.py`: `4 passed`
  - `tests/edgethink/test_ingest_supp_reports_audit.py`: `3 passed, 1 skipped` (sibling external dir absent in temp clone; `4/4 passed` in worktree)

### Resolution Audit for All 9 Previously Failing Clean-Clone Tests (`0` Remaining)

| Category | File / Test | Root Cause & Clean Resolution (Zero Weakened Safeguards) |
|---|---|---|
| **A. Missing clean-clone artifacts (`4`)** | `test_conv_w4_bf16_master_eval.py::test_option_c_bundle_cap_and_dry_run` | Added public-safe synthetic `tmp_path` fallback fixture when untracked `logs/22f/frozen_requests_710_manifest.json` is absent in clean clones (still tests real local file when present; zero sealed/gold data published). |
| | `test_google_qat_23f.py::test_the_job_uploads_the_frozen_seed0_queue_and_serving_prompts` | Same public-safe synthetic `tmp_path` fallback fixture. |
| | `test_h3_affine_23.py::test_moments_are_collected_on_the_rows_the_arm_b_moments_used` | Mocked `wave.bench.frozen_inputs` with deterministic `tmp_path` queue stubs while still testing the exact pinned `EXPECTED_CALIB_ROWS_SHA256` rejection guard. |
| | `test_mechanistic_error_audit.py::test_blinding_payload_and_human_packet_zero_leakage` | Added public-safe synthetic 24-row `dev_math` + 36-row `val160` (`integer`/`numeric`, `gold` key) fixture when untracked local suites are absent; full 200-item blinding & human-packet zero-leakage assertions pass. |
| **B. Mixed-EOL frozen manifest (`2`)** | `test_final300_freeze_and_safeguards.py::test_freeze_manifest_hashes_policies_and_safeguards` | Added `.gitattributes` (not a protected file) pinning exact checkout line endings for all 14 frozen files in `plan_b_final300_freeze_manifest.json` (`scripts/edgethink/wave_g_verify.py text eol=crlf` for historical SHA `c0394e75...`; other 13 `text eol=lf`). Zero frozen hashes altered; zero safeguards weakened. |
| | `test_final300_freeze_and_safeguards.py::test_owner_final300_bundle_verifier_zero_disclosure` | Resolved automatically by `.gitattributes` byte-preserving checkout (`4/4` PASS in fresh clean clone). |
| **C. Stale assertions (`3`)** | `test_final_evaluation_manifest.py::test_final_evaluation_manifest_schema_and_outcome_parity` | Verified `configs/edgethink/final_evaluation_manifest.json` intentionally launches `python3 scripts/edgethink/reproduce_eval.py ...`; updated prefix check to accept `("python ", "python3 ")`. |
| | `test_h3_qat_23.py::test_deploy_job_reads_this_runs_master_and_gates_on_its_digest_without_moments` | Verified `h3_qat_23.py` wraps `check_trained_digest` in `after_pack_hook`'s default `_gate` binding (no runtime defect); updated test introspection to unwrap `_gate` and verify both `check_trained_digest` and `trained_snap_sha256 == "f"*64`. |
| | `test_wave_g_curated.py::test_g1_v4_and_g0_v4_config_plan_parity_and_v3_preservation` | Verified owner-cleared bump of `wave_g_g0_curated.yaml` to `g0_dataset_v5` (`9736b246...`); updated test to assert `g0_dataset_v5` & exact SHA while preserving `g0_v4_restoration_prep` parity checks. |
