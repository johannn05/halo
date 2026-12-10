# EdgeThink B1 Forensic Diagnosis, Tightened B1-R Screening Plan & Conditional Budget Release

**Date:** 2026-12-09 (`$0.00` CPU-only diagnosis & engineering hardening across all providers)  
**Frozen Standalone Flagship:** `H3-QAT-4` (`johannn05/edgethink-h3-qat-4-fallback`, `model.safetensors` SHA-256 `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`)  
**Machine-Readable Audit:** `logs/plan_b/b1_forensic_diagnosis.json` (generated via `scripts/edgethink/b1_forensic_audit.py`)  
**Status:** Strictly CPU-only (`$0.00` spent); zero GPU jobs launched, zero Baseten calls, zero personal funds authorized, zero `reference/` access, `final_review: false`.

---

## 1. Preserved Original B1 Gate Failure, Policy Hashes & Negative Results

The original B1 live calibration run (`6b1a0cb327757469b97134f4`, `Cal-72`, `$1.6615` HF dev + `$0.0178` Baseten Sandbox) **FAILED its prespecified advancement gate** (`advance_to_b3_b4_eligible: false`, `b2_preserved_regardless: true`) and is preserved verbatim in `..\edgethink_plan_b_outputs\b1_gate_decision.json`, `plan_b_bundles.ORIGINAL_B1_PRESERVED_RECORD`, and `logs/plan_b/b1_forensic_diagnosis.json`:

- **Failed original checks:**
  1. `live_cancellation_overhead_ok: false` — `13.34%` logical Stage-1b continuation prefill token share (`22,118 / (158,462 + 7,398)`) vs `<= 12.0%` gate.
  2. `beats_or_matches_random_allocation: false` — `h3_qat_4` `balanced_core` `59/72 (81.94%)` trailed `matched_random` `62/72 (86.11%)` by `-3` items.
- **Preserved negative/diagnostic results (`h3_qat_4`):** `balanced_verified` `58/72 (80.56%)` (`-1` vs `balanced_core`, **`0` sandbox calls**), `deep_core` `58/72 (80.56%)` vs `deep_verified` `62/72 (86.11%)`.
- **Preserved original B1 frozen policy SHA-256 hashes (NEVER overwritten or retired):**
  - `h3_qat_4`: `f293cd5f8aa0dee392370e3c582087f636812c7cb5252fe70498ab191e5eaaf0` (`selector=majority`, `abort_thr=0.35`, `P=3072`)
  - `google_w4_qat`: `fcb7b2bf211caada6f30f77e26f3905572ea007eb228066ce6022825b242379d` (`selector=confidence_weighted`, `abort_thr=0.35`, `P=3072`)
  - `stock_bf16`: `7458701c3d965f227bd3fa18963284d4474b489428f24d5d68cfb33ddf700ea3` (`selector=majority`, `abort_thr=0.35`, `P=3072`)

---

## 2. `$0.00` Identical-Pool Forensic Diagnosis of B1 Hypotheses

Rather than assuming causal explanations from headline mode differences, `scripts/edgethink/b1_forensic_audit.py` isolated selector, critique, pool-sharing, and verifier-gating effects on **identical archived B1 candidate pools**:

### Hypothesis A — "Self-critique-induced regression" -> **Diagnosed as Two Implementation Bugs (Not Critique Choosing Wrong Answers)**

1. **`119/119 (100.0%)` self-critique truncation:** Across all 3 models (`deep_core` + `deep_verified`), every single self-critique call (`23+20=43` `h3_qat_4`, `21+19=40` `google_w4_qat`, `18+18=36` `stock_bf16`) hit `max_tokens=1024` inside `<|channel>thought` and returned `critique_extracted=None`, billing `121,856` tokens for **zero extracted answers (`0/119`)**.
2. **Hardcoded `shortest_valid` fallback overriding `policy.selector`:** Because `crit_key` was always `None`, `_run_own_model_self_critique` fell back to hardcoded `strategy="shortest_valid"` (`edgethink_live_runner.py:1369`) instead of `policy.selector` (`majority` for `h3_qat_4`/`stock_bf16`, `confidence_weighted` for `google_w4_qat`). On the **identical K=5 candidate pool (`44` reasoning items)**:

| Arm | Identical Pool | `majority` | `shortest_valid` | `conf_weighted` | Actual B1 Deep (`0/N` crit extracted) | Apparent Drop vs `policy.selector` |
|---|---|---:|---:|---:|---:|---:|
| `h3_qat_4` (`majority`) | Unverified K=5 (`deep_core`) | **`36/44`** | `34/44` | `34/44` | `34/44` (`23/23` trunc) | **`-2` (100% fallback bug)** |
| `h3_qat_4` (`majority`) | Verified K=5 (`deep_verified`) | **`39/44`** | `38/44` | `38/44` | `38/44` (`20/20` trunc) | **`-1` (100% fallback bug)** |
| `google_w4_qat` (`conf_weighted`) | Unverified K=5 (`deep_core`) | `37/44` | `37/44` | **`38/44`** | `37/44` (`21/21` trunc) | **`-1` (100% fallback bug)** |
| `google_w4_qat` (`conf_weighted`) | Verified K=5 (`deep_verified`) | **`38/44`** | `37/44` | **`38/44`** | `37/44` (`19/19` trunc) | **`-1` (100% fallback bug)** |
| `stock_bf16` (`majority`) | Unverified & Verified K=5 | `40/44` | `40/44` | `40/44` | `40/44` (`36/36` trunc) | `0` |

3. **STEM rational-fraction `/` stripping bug (`_keys_equivalent`):** `normalize_math_answer("36.53")` returns `"3653/100"`, and `re.sub(r"[^0-9eE.+\-]", "", k)` stripped `/` into `"3653100"`, causing equivalent physical values (`36.53` vs `36.50` = `"73/2"`) to fail equivalence! Fixing `_keys_equivalent` to use `_parse_numeric_candidate` drops `deep_verified` critique triggers from `20 -> 5` (`h3_qat_4`), `19 -> 6` (`google_w4_qat`), and `18 -> 3` (`stock_bf16`).

### Hypothesis B — "Zero-call `balanced_verified` & `-1` item vs `balanced_core`" -> **Diagnosed as Three Coupled Bugs**

1. **Non-shared live candidate pools:** `_get_or_gen(0, two_stage=True)` bypassed `reused_by_idx` whenever `two_stage=True`, so `balanced_verified` re-generated independent live `temp=1.0` trajectories instead of sharing `balanced_core`'s `c0` (`only 2/44` attempt-0 texts matched on `h3_qat_4`, `3/44` on `google_w4_qat`, `15/44` on `stock_bf16`), producing **5 outcome flips** (`+2 / -3 = -1`) on `h3_qat_4` with **`0` sandbox calls**.
2. **Disagreement-only gating + dead-code escalation:** `policy.escalate_to_k2_on_long_or_unboxed` was never wired in `run_item_mode`, leaving `37/44` `h3_qat_4` reasoning items at `K=1`. Because `balanced_verified` only ran the blind 9-tool sandbox when `len(set(valid_keys)) > 1`, it skipped `K=1` verification completely (missing `5/7` verifiable clean-wrong `c0`s on `h3_qat_4`, whereas `fast_verified` verified `c0`, falsified `6` wrong answers, and rescued `+2` with `0` regressions).
3. **Unmatched `matched_random` baseline:** `matched_random` bolted a hardcoded `0.20` random `K=2` escalation on top of failure escalation, spending **`+9.2%`** (`h3_qat_4`: `173.0k` vs `158.5k` tok, `meanK_r 1.50` vs `1.20`), **`+29.2%`** (`google_w4_qat`), and **`+17.6%`** (`stock_bf16`) more tokens on an unshared `c0` pool.
4. **Identical-pool offline simulation on archived B1 K=5 traces (`44` reasoning items):** Verifying `c0` first (stopping immediately at `K=1` on `confirmed`, escalating on `falsified`/Core triggers) lifts `h3_qat_4` from `33/44` (`AdapCore`, `173.6k` tok) to **`37/44` (`AdapVer`, `+4` items = `+9.09 pp` on reasoning, `181.1k` tok, `39` sandbox calls)**.

### Additional Engineering Findings
- **Two-stage `P=3072` accounting vs prefix caching:** vLLM logs confirm active prefix caching (`max Prefix cache hit rate`: `59.9%` `h3_qat_4`, `57.3%` `google_w4_qat`, `56.3%` `stock_bf16`), yet OpenAI `usage.prompt_tokens` reports full logical continuation prompt lengths (`3,140–3,174` tok). Separately, `5/7` continued `h3_qat_4` items ran to `6,144` truncation (`0/5` correct) because `fit_per_model_policy` scored full completions rather than `P=3072` prefixes and floored its `eta` grid at `0.35`.
- **Verifier-vs-grader tolerance:** `verify_substitution` used `0.015` relative tolerance (vs `0.01` grader) and an ill-conditioned `Tf - t1` calorimetry residual (`5` `confirmed_but_wrong` + `1` `falsified_but_right` on `h3_qat_4`; `4` `confirmed_but_wrong` on `google_w4_qat`). Tightening to `0.01` + well-conditioned linear `Tf == (m1*c1*t1 + m2*c2*t2)/(m1*c1 + m2*c2)` aligns verifier and grader precision cleanly.

---

## 3. Tightened B1-R Engineering / Policy-Screening Pilot (`<= $1.50` HF Cap, `36` Genuinely Fresh Unseen Items)

- **Epistemic Role:** **Engineering & policy-screening pilot ONLY — NOT definitive statistical validation.** Independent, untouched **`Final-300`** (`240` primary roots + `60` paired robustness variants) remains the sole primary confirmation.
- **Tightened Scope & Budget:**
  - **Fresh Unseen Calibration Pool (`seed = 2026121136`):** **`36` genuinely new, unseen instances** generated from existing frozen `Cal-72` development families (zero new template families invented): `artifacts/edgethink_eval/cal36_b1r_fresh_dev.jsonl` (SHA-256 `1a69e286...34a9`) and `cal36_b1r_fresh_inference_blind.jsonl` (SHA-256 `103aad9a...e432`) — `12` math, `10` STEM, `7` IFEval, `7` tool spanning **all `25/25` `Cal-72` families** with **`0` `Cal-72` instance overlap**, **`0` `Final-300` template-family overlap**, **`0/5` levels of non-sealed contamination**, and **strict inference blindness verified**. The earlier `Cal-36` subset (`856adcf2...` / `b1dc74d9...`) is preserved strictly for offline debugging.
  - **Hard HF Cap:** **`$1.50`** (`timeout_minutes = 32` on `rtx-pro-6000` -> `$1.47` worst case `<= $1.50`; expected **`$0.93`** HF from measured B1 timings + `~$0.025` expected / `$0.10` cap Baseten Sandbox).
  - **Isolated Namespace:** `plan_b_20261210/b1r` and `frozen_policy_b1r_<arm>.json` (preserving original `b1/` and original B1 policy SHA-256s untouched).
  - **Implemented Fixes Verified by CPU Tests:**
    1. **`P3072` retired from primary `Balanced` (`use_two_stage_p3072=False`):** Primary `balanced_core` and `balanced_verified` start from one completed first answer (`c0`) on the identical shared nested `K=5` pool; two-stage `P3072` paths remain opt-in (`use_two_stage_p3072=None/True`) strictly as legacy negative-result controls.
    2. **Final-Answer vs. Partial Verification Safeguard (`VERIFIER_SCOPE_FINAL` vs. `VERIFIER_SCOPE_PARTIAL`):** `balanced_verified` early-stops at `K=1` **ONLY** on `final_answer_sufficient` confirmation and **NEVER** early-stops on `partial_check_only` (partial checks may add soft `+0.35` selection evidence without terminating escalation).
    3. **No-Critique Default `Deep` + Optional Concise Candidate-ID Critique:** `deep_core` / `deep_verified` default to no-critique `policy.selector` (`enable_self_critique=False`). Optional bounded `deep_core_critique_exp` / `deep_verified_critique_exp` evaluate concise `\boxed{Option k}` candidate-ID selection (`max_tokens=2560`) on identical `K=5` pools, reporting **tie-breaking vs. majority-overruling** separately and billing `100%` of failed/truncated critique tokens.
    4. **Fixed STEM fraction equivalence, `0.01` tolerance + linear calorimetry, purely random compute-matched `matched_random`, and revised shared-pool `B3` recosting:** Without two-stage `P3072` and default critique, `B3` reuses `B2` `c0` + generates attempts `1..4` once at `c=32`, dropping revised `B3` from `$5.90` exp / `$8.10` cap (`176m`) to **`$3.56` exp / `$5.50` cap (`120m`)** — saving **`$2.34` exp (`-39.7%`) / `$2.60` cap (`-32.1%`)**.

---

## 3B. Completed `$0.00` Diagnostics (Items 5a–5d & Gold-Leakage Audit)

1. **(a) Root Cause of `uniform_k3` IFEval Drop (`78.6%` vs `85.7%` in `fast_core`):** `uniform_k3` bypasses `fast_core`'s prompt-visible structural checker + targeted repair retry (`check_prompt_visible_structure`), instead drawing 3 unguided `temp=1.0` drafts and voting on `response[:120]` where every draft is a unique singleton (`winning_cluster_size=1`), picking attempt 0 arbitrarily (`h3_qat_4`: `fast_standalone=10/14 [71.4%]`, `fast_core=12/14 [85.7%]`, `uniform_k3=11/14 [78.6%]`).
2. **(b) 500-Seed Genuinely Compute-Matched Random Replay (Archived `Cal-72` K=5 Pools, `44` Reasoning Items):**
   - `h3_qat_4`: No-P3072 `AdapCore` (`sumK=57`, `168.3k` tok) = **`33/44`** vs K-matched rand `31.60` (`+1.40`) / token-matched rand `32.34` `[p05=31, p95=34]` (`+0.66`); No-P3072 `AdapVer` (`sumK=62`, `175.8k` tok) = **`37/44`** vs K-matched rand `31.80` (`+5.20`) / token-matched rand `32.51` `[p05=31, p95=34]` (**`+4.49` items, `+3` above p95**).
   - `google_w4_qat`: `AdapCore` `34/44` vs tok-rand `32.18` `[30, 34]` (`+1.82`); `AdapVer` `35/44` vs tok-rand `32.06` `[30, 34]` (`+2.94`).
   - `stock_bf16`: `AdapCore` `39/44` vs tok-rand `36.30` `[34, 38]` (`+2.70`); `AdapVer` `39/44` vs tok-rand `36.25` `[34, 38]` (`+2.75`).
3. **(c) Post-Fix Verifier False Confirmations & Gold-Leakage Audit:** Across all `408` checked candidates on all 3 models (`157` `h3_qat_4`, `128` `google_w4_qat`, `123` `stock_bf16`), post-fix `confirmed_but_wrong = 0 / 408` and `falsified_but_right = 0 / 408` (down from `9` and `1` pre-fix; `0` errors). Zero evaluator-gold references exist anywhere in `edgethink_live_runner.py` or `plan_b_campaign.py`; `assert_inference_item_blind` enforces strict blindness at every inference/controller entry point.
4. **(d) Exact Sealed End-to-End GPU-Seconds per Correct Answer (All 4 Models, `590 x 3 = 1,770` Completions/Arm):**
   - **`h3_qat_4` (`5.97 GiB`):** `1,071.0s` (`$0.8181`) -> **`0.8589 s/strict`** (`1,247/1,770`) | **`0.8387 s/relaxed`** (`1,277/1,770`) — **leads all 4 models on both strict (`-23.2%` vs BF16, `-41.1%` vs Google W4) and relaxed (`-16.2%` vs BF16, `-13.9%` vs Google W4)**.
   - **`trained_w4_4` (`6.18 GiB`):** `1,163.0s` (`$0.8884`) -> `0.9237 s/strict` (`1,259/1,770`) | `0.8946 s/relaxed` (`1,300/1,770`).
   - **`google_w4_qat` (`11.32 GiB`):** `1,204.0s` (`$0.9197`) -> `1.4576 s/strict` (`826/1,770`) | `0.9741 s/relaxed` (`1,236/1,770`).
   - **`stock_bf16` (`15.36 GiB`):** `1,210.0s` (`$0.9243`) -> `1.1183 s/strict` (`1,082/1,770`) | `1.0008 s/relaxed` (`1,209/1,770`).

---

## 4. Conditional Release of Unused `$12.43` Internal HF Final-Validation Allocation

- **Reconciled Internal HF Allocations (Zero Automatic Personal Spend):**
  - Free HF dev remaining post-B1: `$3.31 - $1.6615 = $1.65` (covers Stage `B0` `$0.45` exp / `$0.69` cap -> leaves `$0.96–$1.20`).
  - Internal HF final-validation allocation: `$16.00 - $3.57` settled mandatory 4-arm sealed eval (`7,080/7,080` verified) = **`$12.43` unused** (strictly an internal budget allocation, currently **`HELD_PENDING_PREREQUISITES`**).
  - Protected reserves (`$20` HF / `$30` Modal), Modal dev (`$8.78`), Modal final-val (`$9.00`), and personal funds (`$0.00` auto-spend) remain untouched.
- **Fail-Closed Release Gate (`plan_b_bundles.evaluate_conditional_final_val_release`):** Releases `$12.43` ONLY when ALL 5 hold:
  1. `sealed_4arm_eval_verified: True` (CLEARED)
  2. `b0_anonymous_repro_passed: True` (PENDING — run B0 first!)
  3. `all_mandatory_validation_obligations_cleared: True` (PENDING)
  4. `actual_hf_billing_reconciled_by_owner: True` (PENDING live HF billing dashboard reconciliation)
  5. `owner_explicit_release_authorized: True` (PENDING explicit owner approval)
- **Downstream Coverage If Conditionally Released (Post-B0):** `$0.96` (conservative post-B0-cap free dev) + `$12.43` = **`$13.39` non-personal HF credits** (`$13.63` at `$0.45` expected B0), which covers **`B1-R` (`$1.50` cap / `$0.93` exp) + `B2` (`$2.90` cap / `$2.19` exp) + Revised no-P3072 `B3` (`$5.50` cap / `$3.56` exp) = `$9.90` combined cap (`$6.68` expected)** with **`$3.49` cap headroom and `$0.00` personal funds required** (and `B1-R..B4` expected `$9.21` / cap `$13.50` also fits expected non-personal HF)!

---

## 5. Procedure-Derived Bootstrap P-Value Resolution Reporting

`sealed_eval_runner.py` and `plan_b_report.py` now compute p-value resolution strictly from the actual resampling procedure (`two_sided_factor = 2`, `n_resamples = B`, step = `min(1.0, 2 / B)`, plus conservative Phipson–Smyth `2*(k+1)/(B+1)` and tie-invariant monotone Holm step-down bounds) rather than printing `0.00000` or assuming a fixed floor like `< 0.0001`:

- For the completed 4-arm sealed evaluation (`B = 10,000`, `two_sided_factor = 2`, raw step `2 / 10,000 = 0.0002`, `m = 9` contrasts per family -> Holm zero-tail bound `9 × 0.0002 = < 0.0018`, `p_holm_plus1 = 0.00180`):
  - **Strict (`m = 9`):** `H3 vs BF16` Overall-590 (`+9.32 pp [+6.84, +11.81]`, `p_raw < 0.0002`, **`p_holm < 0.0018`**), MATH-500 (`+11.73 pp`, **`p_holm < 0.0018`**), AIME (`-4.07 pp`, `p_holm = 0.7200`); `H3 vs Google W4` Overall-590 (`+23.79 pp`, **`p_holm < 0.0018`**), MATH-500 (`+25.67 pp`, **`p_holm < 0.0018`**), AIME (`+13.33 pp`, `p_holm = 0.0020`); `H3 vs W4-4` all n.s. (`p_holm = 1.0000`).
  - **Relaxed (`m = 9`):** `H3 vs BF16` Overall-590 (`+3.84 pp [+1.30, +6.38]`, `p_holm = 0.0130`), MATH-500 (`+6.67 pp`, **`p_holm < 0.0018`**), AIME (`-11.85 pp`, **`p_holm < 0.0018`**); `H3 vs Google W4` Overall-590 (`+2.32 pp`, `p_holm = 0.0928`), MATH-500 (`+4.20 pp`, **`p_holm < 0.0018`**), AIME (`-8.15 pp`, `p_holm = 0.0036`); `H3 vs W4-4` all n.s. (`p_holm >= 0.3498`).
- In `plan_b_report.py::score_final_campaign`, Final-300 contrasts now report **both** exact family-clustered bootstrap p-values (matching the family-clustered CI's actual cluster resampling procedure) and prompt-level paired root p-values with exact resolution displays.
