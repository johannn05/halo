# S1-R Corrected Control & Versioned V3 Improvement Preparation Plan (Prepared Only — NOT Launched)

> **Research & Improvement Freeze Deadline:** **Friday, December 11, 2026, 12:00 PM EST.**  
> **Authorization Status:** **PREPARED ONLY — ZERO ADDITIONAL PAID JOBS LAUNCHED.** Requires explicit owner authorization after inspecting owner-scored `Final-300` verifier diagnostics, `S1`, `S2`, and `S5a` aggregate reports.  
> **Hard Fallback:** Immutable `H3-QAT-4` (`83f8829e...`) + frozen `V2` policies/verifier (`ef7feea9...`, `_BASETEN_FIXED_RUNNER 8ba2ecdc...`) remain completely untouched; abandon any optional `V3` work immediately if execution + scoring + audit cannot cleanly finish before **12:00 PM EST**.

---

## 1. `S1-R` — Corrected Verified-Random Control (`<= $2.00` HF Hard Cap, `$0.06` Sandbox Cap)

### Exact Root Cause of S1 `live_matched_random_verified` Censoring
- In S1 (`logs/supp_s1_operational_audit.json`), all three `live_balanced_verified` arms completed with **`0` Sandbox errors** (`H3`: `157` confirmed / `26` falsified; `Google W4`: `150` / `24`; `BF16`: `156` / `5`).
- However, `live_conditional_runner.py` did **not** call `executor.close()` after `live_balanced_verified` finished, leaving `BasetenBoundedToolExecutor._session_opened_monotonic` ticking across the intervening unverified `live_matched_random` arm (`318–513 s`). That idle wall-time meter pushed cumulative Sandbox billing over the per-job `--sandbox-max-cost-usd 0.02` circuit-breaker before/during arm 6 (`live_matched_random_verified`), censoring `72` calls on H3, `67` on Google W4, and `182/182` on Stock BF16.
- All original S1 records and censoring audits remain preserved verbatim under `artifacts/supp_20261211/s1/` and `logs/supp_s1_operational_audit.json`.

### Surgical Fix (Verified by CPU Unit Test; Zero Edits to Frozen `verified_solver.py`)
1. Close the Sandbox executor **immediately after every verified arm** (`if use_exec is not None and hasattr(use_exec, "close"): use_exec.close()`), guaranteeing **zero** idle Sandbox billing during unverified arms (`BasetenBoundedToolExecutor` lazily opens a fresh microVM session only when the next verified arm runs).
2. Add optional `--override-emp-bv-k2-rate` and `--override-emp-bv-k3-given-k2-rate` CLI flags to `live_conditional_runner.py` so `S1-R` can match S1's exact observed `live_balanced_verified` escalation probabilities (`H3: 0.1944 / 0.4286`, `Google W4: 0.3278 / 0.3559`, `BF16: 0.2000 / 0.3333` — verified from `logs/supp_s1_operational_audit.json`) with identical frozen 9-tool verifier access, identical `select_candidate` logic, identical warmup, and dedicated `$0.02`/model Sandbox cap with zero intervening unverified arms.

### Costed `S1-R` Alternatives (`<= $2.00` HF Cap)
| Option | Scope (3 Disjoint 80-Item Final-300 Root Partitions, `240` Roots) | Timeouts (3 Parallel RTX PRO 6000) | Expected HF USD | Hard HF Cap | Hard Sandbox Cap |
|---|---|---|---:|---:|---:|
| **S1-R Option A (Recommended — All 3 Models)** | `live_matched_random_verified` on `H3-QAT-4`, `Google W4 QAT`, `Stock BF16` matched to S1's exact observed `(p_k2, p_k3\|k2)` rates + warmup (zero idle arms; dedicated Sandbox session) | `11m + 12m + 15m = 38m` | **`~$1.18`** | **`$1.7417`** (`<= $2.00`) | **`$0.06`** (`$0.02`/model) |
| **S1-R Option B (Consecutive Paired Re-Run, 2 Models)** | Consecutive `live_balanced_verified` -> `close()` -> `live_matched_random_verified` on `H3-QAT-4` + `Stock BF16` | `18m + 24m = 42m` | `~$1.42` | `$1.9250` (`<= $2.00`) | `$0.06` (`$0.03`/model) |

- **Storage Impact:** `~6 MB` (`0.006 GB`, safely within `< 95.0 GB`).
- **Trigger Gate:** Await owner-scored S1 accuracy reports (`s1_scored_{h3_qat_4,google_w4_qat,stock_bf16}.json`) before authorizing `S1-R`.

---

## 2. Versioned `V3` Inference / Verifier Improvement Campaign (Up to `$10.00` HF, Separately Gated)

### Non-Negotiable Scientific & Provenance Rules for Any `V3` Work
1. **Pick AT MOST ONE empirically strongest candidate** after reviewing owner-scored diagnostics — never attempt all three indiscriminately under the 12:00 PM EST deadline.
2. **Strict Versioning & Immutability:** Frozen `V2` policies, `verified_solver.py`, `edgethink_live_runner.py`, `edgethink_eval_suite.py`, `plan_b_report.py`, and all `Final-300` / `S1` / `S2` / `S5a` / `S4` artifacts remain byte-for-byte untouched. Any `V3` code lives in separate versioned modules (`*_v3.py`, `configs/edgethink/v3_policies/`).
3. **No Leakage / No Confirmation on Revealed `Final-300`:** Revealed `Final-300` diagnostics may motivate a hypothesis, **never** serve as an independent confirmation test set for a `V3` change! All `V3` thresholds/fixes are calibrated strictly on development suites (`Cal-72` / `Cal-36` / `Frozen 710` / `validation_160_v2`) and confirmed on a **genuinely fresh, unseen, owner-isolated confirmation holdout** before **12:00 PM EST**.

### Candidate Decision Matrix (Ranked by Diagnostic Trigger)

| Candidate | Empirical Trigger Required from Owner Reports | Scoped Technical Change (Versioned `V3`) | Dev Calibration | Fresh Independent Confirmation (Never Revealed Final-300!) | Est. Cost / Wall |
|---|---|---|---|---|---|
| **V3-A: Targeted Deterministic Verifier Bug Fix (`verifier_v3`)** | `final300_owner_verifier_and_trigger_diagnostics.json` shows H3's `7/207` BV & `23/950` DV false final confirmations cluster in 1–3 specific deterministic parser/scope bugs (e.g., partial equation check promoted to `final_answer_sufficient`, wrong tolerance/unit mapping) | New `verified_solver_v3.py` fixing strictly the diagnosed scope/parser defect(s) (downgrading ambiguous checks to `partial_check_only` or fixing deterministic equation check) — zero arbitrary code execution | `Cal-72` + `Cal-36` + unit regression tests (`0` false confirmations on dev) | Brand-new owner-seeded unseen `Fresh-180` math+STEM holdout (`0` family overlap or fresh parameter seeds from owner outside git), 3 models `V2` vs `V3` side-by-side (`K=3` shared pool + live BasetenSandbox) | `~$4.20` HF (`$6.00` cap) + `$0.05` Sbx; `~22 min` parallel |
| **V3-B: Calibrated General-Intelligence Confidence Routing (`gi_conf_v3`)** | `s2_mmlu_pro_700_scored_*.json` shows strong logprob calibration (`ECE < 0.08`) and meaningful recoverable headroom where calibrated `(tau_p, tau_margin)` beats 500-seed token-matched random `p95` | Versioned `gi_router_v3.py` with temperature-scaled option confidence `(T, tau_p, tau_margin)` calibrated strictly on development split | `MMLU-Pro` non-overlapping dev split (`280` items) or Frozen-710 `MMLU-Pro-240` | Brand-new non-overlapping `MMLU-Pro-350` (`25/disc × 14`, strictly disjoint from both Frozen-710 and S2-700), 3 models `K=3` | `~$2.10` HF (`$3.80` cap); `~15 min` parallel |
| **V3-C: Validated Confidence-Weighted Math Selection (`selector_v3`)** | `S4` (`AdvMath 200`) + `S2` show `boxed_span_mean_lp` / `p_opt_chosen` weighted selection beats plain `majority` reliably across models with zero regressions | Versioned `selector_v3.py` combining answer-cluster consensus + calibrated `boxed_span_mean_lp` | `dev_math` (`150`) + `validation_160_v2` (`160`) | Brand-new non-overlapping `Fresh-AdvMath-150` (`Omni-MATH` + pre-2024 `AIME`, strictly disjoint from `S4-200`), 3 models `K=5` | `~$3.70` HF (`$5.50` cap); `~22 min` parallel |

### Noon EST Schedule Guardrail
- **Latest safe launch for `V3` confirmation jobs:** **Friday, Dec 11, 10:30 AM EST** (leaving `30–40 min` execution + `30 min` owner-side scoring + `20 min` audit/commit before `12:00 PM EST` hard freeze).
- **Latest safe launch for `S1-R`:** **Friday, Dec 11, 11:00 AM EST** (`~15 min` execution + `15 min` owner scoring).
- If prerequisites do not clear by those cutoffs, skip optional `V3` and preserve the clean, frozen `H3-QAT-4` + `V2` evidence package.

---

## 3. Standing Readiness (`S6` & `S3` — Not Launched)
- **`S6` Behavioral Analysis (Baseten Model API credits only, `$0.00` HF):** Ready per `docs/S3_S4_S6_PREPARATION_PLAN.md`; strictly gated on owner completion of the 30-item blinded human review (`human_check_review.py --ui web`, `--lock`, `mechanistic_error_audit.py --score-human-check`), class-specific reliability check, and privacy verification.
- **`S3` Seed Robustness (`$3.63` exp / `$5.23` cap):** Remains prepared in `docs/S3_S4_S6_PREPARATION_PLAN.md`; do NOT launch unless explicitly authorized after `S4`/`S1-R`/`V3` priorities settle.
