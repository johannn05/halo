# Final-300 CPU Forensic Reporting Addendum (v1)

> **Provenance & Immutability:** Original aggregate reports (`plan_b_final_report.json` and `plan_b_tables.md`), frozen runner/scoring scripts, frozen policies, frozen verifiers, and frozen graders remain byte-for-byte untouched. Zero owner gold files were accessed to produce this addendum.
> **Original `plan_b_final_report.json` SHA-256:** `c7cc6250b626412f18dd9ae091aeb326d8da6aa20b37f9fbd1d6de16413ace29` (verified intact: `True`)
> **Original `plan_b_tables.md` SHA-256:** `280f808b736c0e2555517e30e6b43468a0409c5e58862ecec76e04c42ca386cb` (verified intact: `True`)

## A. Six-Way Compute & Latency Accounting Separation

**Confirmed Defect:** edgethink_live_runner.py stores per-request HTTP latency in CandidateTrace.gpu_seconds, run_item_mode sums candidate latencies per item, and score_runner_outputs sums across all 300 concurrent (concurrency=32) items and multiplies by $2.75/hr, inflating GPU-seconds and USD by ~30.0x-30.5x. Additionally, B3 shared-pool replay stores CPU replay loop elapsed time (~0.0004s) in item wall_seconds, causing median_s/p90_s to reflect near-zero CPU replay latency rather than GPU inference latency.

### Standalone B2: Actual Batch Wall vs. Mislabeled Summed Concurrent Request Durations

| Model | Actual Batch Inference Wall (s) | Batch GPU Equiv ($) | Arm Total Wall w/ Startup (s) | Reported Mislabeled GPU-s (Summed c=32 HTTP) | Reported Mislabeled USD | Inflation Ratio | Effective Gen tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `h3_qat_4` | 165.23 | $0.1262 | 371.33 | 5008.8 | $3.8262 | 30.31x | 3628.3 |
| `stock_bf16` | 235.64 | $0.1800 | 428.77 | 7058.3 | $5.3917 | 29.95x | 2362.0 |
| `google_w4_qat` | 193.55 | $0.1479 | 390.60 | 5842.2 | $4.4628 | 30.18x | 3142.4 |
| `trained_w4_4` | 169.34 | $0.1294 | 428.54 | 5157.5 | $3.9398 | 30.46x | 3516.5 |

- **Actual settled HF job billing:** B2 (all 4 models combined, 1 job `6b1b3b6d1d2c2e31c0b34b8d`) = `1,629s` running / `1,636s` total (`$1.2444` / `$1.2497`). B3 (3 parallel jobs) = `$3.0944` running / `$3.1075` total. Combined B2+B3 settled HF = `$4.3388` running / `$4.3572` total.
- **Actual Baseten Sandbox:** `4138` calls, `$0.02817` estimated total.
- **B3 Replay Latency Defect:** Every B3 mode in `plan_b_final_report.json` reports near-zero `median_s`/`p90_s` (`~0.0004s`), reflecting CPU replay timing rather than GPU inference latency.
- **Live Conditional Wall Time:** Explicitly NOT established by B3 shared-pool replay; measured separately in live conditional experiment S1.

## B. Oracle Headroom & Denominator Audit

- **Bug 1 (Negative `-40.62 pp` Headroom):** nested_ceilings_and_selectors.oracle_selection_headroom_pp mixed mismatched denominators: it computed pass@K only over the conditional escalated subset (items with len(candidates) >= K, which are disproportionately hard items — e.g. n=21 -> 11/21 = 52.38% on H3 balanced_verified) and subtracted actual selector accuracy over all 300 items (93.00%), yielding -40.62 pp.
- **Bug 2 (`Recov%` Label Ambiguity):** plan_b_tables.md printed fraction_of_oracle_correct_recovered (mode_acc / pass@5, e.g., 94.8% for H3 balanced_verified) under the compact header '(Recov%)', which can be confused with true incremental recoverable headroom ((mode - pass@1) / (pass@5 - pass@1) = 11/20 = 55.0% for Balanced Verified and 16/20 = 80.0% for Deep Verified on the fixed 180-root reasoning population).

### Corrected Fixed-Population Oracle Decomposition (n = 180 Distinct Reasoning Roots)

| Model | pass@1 | pass@3 | pass@5 | Total Incremental Headroom | Balanced Core (% Inc / % Tot) | Balanced Verified (% Inc / % Tot) | Deep Verified (% Inc / % Tot) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `h3_qat_4` | 153/180 (85.00%) | 170/180 (94.44%) | 173/180 (96.11%) | +20 (+11.11 pp) | 157/180 (20.0% / 90.8%) | 164/180 (55.0% / 94.8%) | 169/180 (80.0% / 97.7%) |
| `google_w4_qat` | 131/180 (72.78%) | 171/180 (95.00%) | 176/180 (97.78%) | +45 (+25.00 pp) | 159/180 (62.2% / 90.3%) | 171/180 (88.9% / 97.2%) | 175/180 (97.8% / 99.4%) |
| `stock_bf16` | 153/180 (85.00%) | 179/180 (99.44%) | 180/180 (100.00%) | +27 (+15.00 pp) | 173/180 (74.1% / 96.1%) | 175/180 (81.5% / 97.2%) | 179/180 (96.3% / 99.4%) |

## C. Unique-Generation Token Accounting Reconciliation

**Confirmed Defect:** In edgethink_live_runner.py, structural IF/tool repair retries and fast_verified verifier retries append the retry CandidateTrace to item.candidates (so its completion_tokens enter generated_kept) AND also record its tokens in retry_tokens, after which total_generated_billed sums generated_kept + retry_tokens, double-counting every retry candidate's completion tokens.
- **H3 Headline Pareto Ratios Confirmed Exact:** `balanced_core`, `balanced_verified`, `uniform_k3`, `deep_core`, and `deep_verified` have **0 double-counted tokens** on H3 (`fast_verified` only was inflated by `+49,815`: `699,138 -> 649,323`). H3 `balanced_verified` saves **`53.10%`** unique generated tokens vs `uniform_k3` and **`70.99%`** vs `deep_verified`.
- **500-Seed Token-Matched Random Controls Unaffected:** Double-counted excess on the 180 distinct reasoning roots is strictly `0` for `balanced_core` and `balanced_verified` across all 3 models (`True`).

| Model & Mode | Strict Acc (300) | Reported Billed Toks | True Unique Gen Toks | Double-Counted Excess | Reused c0 Toks | New Gen Toks | Implied Batch GPU-s (Est.) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `h3_qat_4::fast_standalone` | 88.00% | 599,508 | 599,508 | +0 | 599,508 | 0 | 165.2 |
| `h3_qat_4::fast_core` | 88.00% | 599,508 | 599,508 | +0 | 599,508 | 0 | 165.2 |
| `h3_qat_4::fast_verified` | 90.67% | 699,138 | 649,323 | +49,815 | 599,508 | 49,815 | 179.0 |
| `h3_qat_4::balanced_core` | 89.33% | 931,204 | 931,204 | +0 | 599,508 | 331,696 | 256.6 |
| `h3_qat_4::balanced_verified` | 93.00% | 850,291 | 850,291 | +0 | 599,508 | 250,783 | 234.3 |
| `h3_qat_4::uniform_k3` | 89.67% | 1,813,073 | 1,813,073 | +0 | 599,508 | 1,213,565 | 499.7 |
| `h3_qat_4::deep_core` | 92.00% | 2,931,001 | 2,931,001 | +0 | 599,508 | 2,331,493 | 807.8 |
| `h3_qat_4::deep_verified` | 95.33% | 2,931,001 | 2,931,001 | +0 | 599,508 | 2,331,493 | 807.8 |
| `google_w4_qat::fast_standalone` | 77.00% | 608,208 | 608,208 | +0 | 608,208 | 0 | 193.6 |
| `google_w4_qat::fast_core` | 78.33% | 611,030 | 609,619 | +1,411 | 608,208 | 1,411 | 194.0 |
| `google_w4_qat::fast_verified` | 81.67% | 696,046 | 652,127 | +43,919 | 608,208 | 43,919 | 207.5 |
| `google_w4_qat::balanced_core` | 91.33% | 980,036 | 978,689 | +1,347 | 608,208 | 370,481 | 311.4 |
| `google_w4_qat::balanced_verified` | 96.00% | 951,366 | 949,947 | +1,419 | 608,208 | 341,739 | 302.3 |
| `google_w4_qat::uniform_k3` | 93.33% | 1,835,305 | 1,835,305 | +0 | 608,208 | 1,227,097 | 584.0 |
| `google_w4_qat::deep_core` | 95.67% | 2,981,361 | 2,980,041 | +1,320 | 608,208 | 2,371,833 | 948.3 |
| `google_w4_qat::deep_verified` | 98.00% | 2,981,813 | 2,980,267 | +1,546 | 608,208 | 2,372,059 | 948.4 |
| `stock_bf16::fast_standalone` | 85.33% | 556,578 | 556,578 | +0 | 556,578 | 0 | 235.6 |
| `stock_bf16::fast_core` | 87.67% | 562,816 | 559,697 | +3,119 | 556,578 | 3,119 | 237.0 |
| `stock_bf16::fast_verified` | 88.00% | 583,594 | 570,086 | +13,508 | 556,578 | 13,508 | 241.4 |
| `stock_bf16::balanced_core` | 96.67% | 833,876 | 830,687 | +3,189 | 556,578 | 274,109 | 351.7 |
| `stock_bf16::balanced_verified` | 97.33% | 740,463 | 737,380 | +3,083 | 556,578 | 180,802 | 312.2 |
| `stock_bf16::uniform_k3` | 96.67% | 1,674,030 | 1,674,030 | +0 | 556,578 | 1,117,452 | 708.7 |
| `stock_bf16::deep_core` | 98.67% | 2,690,199 | 2,687,010 | +3,189 | 556,578 | 2,130,432 | 1137.6 |
| `stock_bf16::deep_verified` | 99.00% | 2,690,271 | 2,687,046 | +3,225 | 556,578 | 2,130,468 | 1137.6 |

## D. Statistical Consistency & Bootstrap Disclosure

**Confirmed Defect:** plan_b_report.py:1160-1165 conditioned DEPLOY_VERIFIED_SUPERIORITY on (sig_pos and false_conf == 0), routing any mode with sig_pos=True and false_conf > 0 (specifically H3 deep_verified: +6.67 pp, 38-family 95% CI [+2.15, +11.88], p_holm_fam=0.0128 < 0.05, but 23 false final confirmations) into the catch-all elif branch hardcoded as 'DIRECTIONAL_GAIN_INCONCLUSIVE_UNDER_HOLM_FAMILY_CI'.

| H3 Mode | Statistical Evidence (38-Family Holm) | Verifier Reliability Gate | Preserved Deployment Gate | Corrected Composite Label |
|---|---|---|---|---|
| `balanced_core` | `INCONCLUSIVE_UNDER_HOLM_FAMILY_CI` | `NOT_APPLICABLE_UNVERIFIED_CORE` | `False` | `DIRECTIONAL_GAIN_INCONCLUSIVE_UNDER_HOLM_FAMILY_CI` |
| `balanced_verified` | `INCONCLUSIVE_UNDER_HOLM_FAMILY_CI` | `FAILED_FALSE_FINAL_CONFIRMATIONS_7` | `False` | `DIRECTIONAL_GAIN_INCONCLUSIVE_AND_BLOCKED_BY_VERIFIER` |
| `deep_core` | `INCONCLUSIVE_UNDER_HOLM_FAMILY_CI` | `NOT_APPLICABLE_UNVERIFIED_CORE` | `False` | `DIRECTIONAL_GAIN_INCONCLUSIVE_UNDER_HOLM_FAMILY_CI` |
| `deep_verified` | `STATISTICALLY_SUPPORTED_UNDER_HOLM_FAMILY_CI` | `FAILED_FALSE_FINAL_CONFIRMATIONS_23` | `False` | `STATISTICALLY_SUPPORTED_BUT_BLOCKED_BY_VERIFIER_FALSE_CONFIRMATIONS` |

- **Bootstrap Resolution:** `B=5000` cluster resamples over `38` template families; finite empirical two-sided floor `2 / (B + 1) = 2 / 5001 = 0.0004 before Holm adjustment`; Holm-Bonferroni step-down across 8 preregistered primary contrasts (m=8 -> min adjusted floor = 8 * 0.0002 = 0.0016). Empirical bootstrap tail frequencies are finite-resample simulation estimates, NOT exact parametric hypothesis-test p-values; failure to reject is NEVER interpreted as equivalence or non-inferiority.

## E. Verifier Reliability & Execution Call Reconciliation

- **Exact Call Identity Verified Across All Modes (`True`):** Exact identity holds for every arm and mode: sandbox_calls == final_answer_sufficient + partial_check_only + falsified + error. Inconclusive outcomes occur BEFORE Sandbox dispatch whenever extract_blind_verification_spec returns None (item family outside the 9 deterministic verifier tools), explaining why total candidate evaluations (calls + inconclusive) exceed Sandbox call counts.
- **Frozen Tolerance Preservation:** Documented cal_ohms_series_parallel-001 numerical residual mismatch between frozen verifier and grader was intentionally preserved unmodified after screening per freeze discipline.
- **Owner-Side Gold-Dependent Error Concentration Script:** `scripts/edgethink/plan_b_owner_verifier_diagnostics.py` (aggregates only; zero gold printed).

## F. Mechanistic Routing Trigger Analysis (Asymmetric Core Gains)

**Status:** `STRONGLY_SUPPORTED_BY_BLIND_TRIGGER_DECOMPOSITION_PENDING_OWNER_BUCKET_RECOVERY_CONFIRMATION`

Blind trigger decomposition directly explains the asymmetric Core gains: H3-QAT-4 produced ZERO non-truncated invalid-format reasoning c0 outputs (0/240) and ZERO IF/tool structural retries (0/60), leaving 0/110 STEM items escalated under Balanced Core. By contrast, Google W4 produced 39 non-truncated invalid-format reasoning c0s + 5 IF/tool retries (Balanced Core +14.33 pp / +43 rescues), and Stock BF16 produced 24 non-truncated invalid-format reasoning c0s + 7 IF/tool retries (Balanced Core +11.33 pp / +34 rescues). On H3, Balanced Verified triggered 15 verifier falsifications on clean, short, well-formatted c0 answers (all 15/15 in STEM, plus 4 on long/truncated c0s = 19 total c0 falsifications, raising STEM roots from 82.50% [66/80] to 91.25% [73/80] under Balanced Verified and 92.50% [74/80] under Deep Verified, with +15/-0 Balanced Verified rescues), compared to only 2 clean short valid-format falsifications on Stock BF16 (3 total c0 falsifications). Exact per-bucket recovery rates conditional on gold correctness are verified on the owner side via scripts/edgethink/plan_b_owner_verifier_diagnostics.py.

| Model | B2 Valid Format | Non-Trunc Invalid Reasoning c0 | IF/Tool Retries | STEM Esc (Core -> Verified) | Clean Short Valid c0 Falsified (Total / STEM) | Core Gain (Rescues) | Verified Gain (Rescues) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `h3_qat_4` | 278/300 (92.67%) | 0/240 | 0/60 | 0 -> 15 | 15 (15 STEM) | +1.33 pp (+4) | +5.00 pp (+15) |
| `google_w4_qat` | 234/300 (78.00%) | 39/240 | 5/60 | 6 -> 18 | 14 (13 STEM) | +14.33 pp (+43) | +19.00 pp (+57) |
| `stock_bf16` | 250/300 (83.33%) | 24/240 | 7/60 | 4 -> 6 | 2 (2 STEM) | +11.33 pp (+34) | +12.00 pp (+36) |
