# Blinded 200-Trajectory Behavioral Error-Classification Pilot Report

**Date:** 2026-12-09  
**Execution:** Strictly offline via Baseten Model APIs (`$0.9221` actual of `$2.20` cap; `$0.00` HF / `$0.00` Modal / `$0.00` Baseten Sandbox / `$0.00` personal).  
**Code & Artifacts:** `scripts/edgethink/mechanistic_error_audit.py`, `tests/edgethink/test_mechanistic_error_audit.py`, `logs/mechanistic_audit/pilot200_summary.json`, `logs/mechanistic_audit/pretransmission_gate.json`, `artifacts/mechanistic_audit/human_check_30.jsonl` (SHA-256 `00ebb26cdd646e7edd219c1bb581df92a24c08d8b39f43e2706824366b462362`).

> **Epistemic Boundary:** This pilot classifies **observable behavioral reasoning failures** from visible thought/answer traces. It does **not** establish internal neural/weight mechanisms, and it is **not** a ground-truth correctness oracle. Findings may inform development-only controller design, NEVER Final Suite selection or threshold tuning.

---

## 1. Pre-Transmission Gate & Spend Accounting

- **Pre-Transmission Gate (`PASSED`, `0` violations):** Verified Baseten Model APIs Zero Data Retention (ZDR) for synchronous requests and contractual prohibition on training on customer content; verified all 200 items originate strictly from owner-approved non-sealed sources (`140` `deepscaler_dev_math`, `30` `openr1_math`, `22` `nemotron_science_mcq`, `8` `nemotron_science_rqa`). Excluded `100%` of sealed `reference/` benchmarks, quarantined NuminaMath human solutions, private coding-agent trajectories, model names, checkpoint hashes, gold answers, and gold scores.
- **Actual Expenditure (`250/250` HTTP 200, `0` budget refusals, `233.2 s` wall time):**
  - `deepseek-ai/DeepSeek-V4.1-Flash` (`N=200`): `801,683` prompt + `214,951` completion tokens = **`$0.4984`** (`200/200` valid JSON, `0` unclassifiable, `3` ambiguous, `104/112 = 92.9%` error quotes verbatim-matched to trajectory coordinates).
  - `deepseek-ai/DeepSeek-V4-Pro-0813` (`N=50`): `188,566` prompt + `44,140` completion tokens = **`$0.4237`** (`44/50` valid JSON; **`6/50` unclassifiable strictly due to `finish_reason="length"` at `max_tokens=2048`** while spending `6,812–8,629` chars in internal reasoning before emitting JSON).
  - **Total Baseten Model API Spend:** **`$0.9221`** (`41.9%` of `$2.20` cap).

---

## 2. Inter-Rater Agreement (`DeepSeek-V4.1-Flash` vs. `DeepSeek-V4-Pro-0813`)

| Metric | **Strict Intent-to-Treat (`N=50`, incl. 6 Pro length truncations)** | **Parsed-Pair Subset (`N=44` where both emitted valid JSON)** |
|---|---:|---:|
| **Raw 8-Class Agreement** | **`82.00%`** (`41/50`, 95% CI `[70.0%, 92.0%]`) | **`93.18%`** (`41/44`, 95% CI `[84.1%, 100.0%]`) |
| **Overall Cohen's κ** | **`0.7537`** (95% CI `[0.6071, 0.8823]`) | **`0.9003`** (95% CI `[0.7742, 1.0000]`) |
| **Coarse `valid_reasoning` vs `any_error`** | **`92.00%`**, κ = **`0.8387`** | **`93.18%`**, κ = **`0.8642`** |

### Class-Specific Agreement (`N=50` ITT / `N=44` Parsed)

| Taxonomy Class | Flash (`N=50`) | Pro (`N=50`) | Both+ | ITT Binary κ / F1 (`N=50`) | Parsed Binary κ / F1 (`N=44`) |
|---|---:|---:|---:|---:|---:|
| `valid_reasoning` | 24 | 20 | 20 | `0.8387` / `0.9091` | `0.8642` / `0.9302` |
| `logic_leap` | 14 | 11 | 11 | `0.8408` / `0.8800` | `1.0000` / `1.0000` |
| `arithmetic_slip` | 5 | 4 | 3 | `0.6341` / `0.6667` | `0.8451` / `0.8571` |
| `setup_misread` | 3 | 4 | 3 | `0.8466` / `0.8571` | `0.8451` / `0.8571` |
| `premature_abandonment` | 2 | 2 | 2 | `1.0000` / `1.0000` | `1.0000` / `1.0000` |
| `loop_degeneration` | 1 | 1 | 1 | `1.0000` / `1.0000` | `1.0000` / `1.0000` |
| `format_box_failure` | 1 | 2 | 1 | `0.6575` / `0.6667` | `0.6563` / `0.6667` |
| `algebraic_manipulation` | 0 | 0 | 0 | `N/A` (0 in `N=50`; 6 in `N=200`) | `N/A` |
| `unclassifiable` (Pro length cap) | 0 | 6 | 0 | `0.0000` / `0.0000` | excluded |

### Confusion Matrix (`N=50`, Flash Rows × Pro Columns; Non-Zero Entries Only)
- Diagonal exact matches (`41/50`): `valid_reasoning=20`, `logic_leap=11`, `arithmetic_slip=3`, `setup_misread=3`, `premature_abandonment=2`, `loop_degeneration=1`, `format_box_failure=1`.
- Non-truncation substantive disagreements (`3/44`):
  1. `Flash=valid_reasoning` vs `Pro=arithmetic_slip` (`1`, `blind_44b8b9529102`, `gold=True`): model made an early sign slip, caught & self-corrected it, and reached the exact right boxed answer (`Pro` marked `ambiguous=true`).
  2. `Flash=valid_reasoning` vs `Pro=setup_misread` (`1`, `blind_cfc29f656c87`, `gold=False`): physics wording ambiguity (speed relative to moving column vs ground speed).
  3. `Flash=valid_reasoning` vs `Pro=format_box_failure` (`1`, `blind_fe6bbaf73319`, `gold=False`): correct derivation (`2/3`) without clean `\boxed{}` formatting (`Pro` caught the formatting miss).
- Pro length-truncation disagreements (`6/50`): `Flash=logic_leap` (3), `Flash=arithmetic_slip` (2), `Flash=valid_reasoning` (1) -> `Pro=unclassifiable` (`comp_toks=2048, finish_reason=length`).

---

## 3. Pilot Behavioral Distribution (`N=200`, Flash) & Key Diagnostic Caveats

- **Overall `N=200` Distribution:** `valid_reasoning: 88`, `logic_leap: 46`, `setup_misread: 22`, `arithmetic_slip: 18`, `premature_abandonment: 11`, `format_box_failure: 6`, `algebraic_manipulation: 6`, `loop_degeneration: 3`.
- **Paired `dev_math` (`20` prompts × `7` models):** `H3-QAT-4` (`12` valid, `4` logic_leap, `2` setup_misread, `1` format_box, `1` arithmetic_slip, `0` loops) and `Trained W4-4` (`12` valid) lead `Stock BF16` (`11`), `Google W4 QAT` (`10`), `G0 v5` (`10`), `H3-Affine-4` (`9`), and `G1 v4` (`7` valid, `7` logic_leap, `2` loop_degeneration).
- **First-Error Localization Signal — Controlled Correction (Suite-Mixing Confound Resolved):**
  - *Earlier unstratified report retracted:* The pooled median (`H3-QAT-4 = 1,989` tok vs `Stock BF16 = 4,335` tok) was severely confounded by pooling `validation_160_v2` (caps `4,096` STEM / `6,144` math, present ONLY in `h3_qat_4` and `g0_v5`) with `dev_math` (cap `8,192`, 100% of the other 5 models) and using an upper-median index on even `n`.
  - *Suite-stratified & length-controlled result (`logs/mechanistic_audit/pilot200_controlled_analysis.json`, `200/200` `trajectory_sha256` verified):*
    - On matched `dev_math` (`N=20` prompts × `7` models, seed 0): `H3-QAT-4` median full-text error position is **`3,556` tok** (normalized fraction **`0.77`**, `n=8` errors, `12` error-free valid) vs `Stock BF16` **`4,335` tok** (normalized **`0.86`**, `n=9`), `Google W4 QAT` **`4,208` tok** (`0.64`, `n=10`), `Trained W4-4` **`2,524` tok** (`0.63`, `n=8`), `H3-Affine-4` **`1,768` tok** (`0.48`, `n=11`), `G0 v5` **`5,053` tok** (`0.89`, `n=10`), `G1 v4` **`3,315` tok** (`0.77`, `n=13`).
    - On matched-prompt dual-error pairs (`dev_math`): `Δfull_pos(H3-QAT-4 − Stock BF16)` median = **`+205` tok** (`Δfrac = +0.07`, `Δlen = -889` tok, `n=7`); `H3-QAT-4` is shorter overall, NOT earlier in normalized progress. Only PTQ `H3-Affine-4` errs genuinely earlier than `Stock BF16` (`Δfull_pos = -1,465` tok, `Δfrac = -0.22`, `n=9`).
    - On `validation_160_v2` (`N=30` matched prompts × `2` models): `H3-QAT-4` median **`1,829` tok** (`frac 0.49`, `n=23`, `7` error-free) vs `G0 v5` **`1,907` tok** (`frac 0.46`, `n=20`, `10` error-free); paired `Δfull_pos` median **`+70` tok**, `Δfrac = 0.00` (`n=19`). Split by domain cap: `val160 math` (cap `6,144`) median `2,114` (`0.78`) vs `val160 stem` (cap `4,096`) median `1,438` (`0.48`).
    - *Prefix censoring (`T ∈ {512, 1024, 2048, 3072}`, error-free trajectories retained in risk sets):* On `dev_math` `H3-QAT-4` at `T=3072`, `9/12` valid traces have already finished and `3/8` errors occurred `≤3072`, leaving `8` open traces (`3` valid-open, `5` post-3072 errors). On `val160` `H3-QAT-4` at `T=3072`, `6/7` valid traces finished and `17/23` errors occurred `≤3072`, leaving `1` valid-open vs `6` post-3072 errors.
    - *Localization reliability caveats:* Verbatim full-text quote match is `99/112` (`88.4%`; `104/112` with whitespace normalization on audit text), **`30/99` (`30.3%`) of matched quotes fell after `<channel|>` in the final answer channel** (late-localization bias), `9` quotes occurred multiple times, and the 16k-char middle-elided audit truncation distorted coordinates on `29/112` error traces by median `157` tok (mean `440.6` tok, max `3,604` tok). Across `21` Flash-vs-Pro dual-error items, median `|Δpos| = 19` tok (mean `686.7`, max `3,272`) and prefix-threshold agreement is `100%` (`T=512, 1024`), `90.5%` (`T=2048`), `81.0%` (`T=3072`).
- **Critical Limitation & Adjudication Requirement (71.5% Strict vs. Validity Matrix):**
  - Strict 2×2 (`N=200`, `71.5%` agree): `61` `gold_ok & flash_valid`, `82` `gold_wrong & flash_error`, **`30` `gold_ok & flash_error`**, **`27` `gold_wrong & flash_valid`**. Relaxed unboxed grading shifts agreement only slightly to **`73.0%`** (`66 / 32 / 22 / 80`).
  - **All 30 + 27 discordant items require human adjudication** — do NOT automatically attribute the 30 to coincidental correctness or the 27 to formatting failures! Preliminary forensic triage (`pilot200_controlled_analysis.json`):
    - **`27` `gold_wrong & flash_valid` (`7/27` unboxed, `5/27` fixed by relaxed):** `11` suspected upstream `dev_math` gold defects (`dev_math-25119` ×6 [true `9/14` vs gold `1/4`], `dev_math-29436` ×5 [true `39` vs gold `40`]), `6` strict degree-symbol rejection (`30^\circ` vs `30` on `dev_math-11110`), `5` unboxed exact matches, `3` `val160` specification/symbolic ambiguities (series vs parallel RLC; `m` vs formula), and `2` rounding / blind-LLM false positives. *(Retracts earlier imprecise note conflating BF16+Google W4 total count `11` with their unboxed count `6`.)*
    - **`30` `gold_ok & flash_error`:** `9` unproved uniqueness / shortcut steps (`dev_math-8149` ×6 + Olympiad items), `4` broken/inconsistent problem-statement workarounds (`dev_math-31783` ×4), `4` tolerance-masked / non-decisive numerical slips, `4` setup discrepancies reaching matching answer, `1` abandoned derivation guessing answer, and `8` other logic-leap cases requiring human adjudication.
  - **Stratified-Pilot Caveats:** `N=200` (seed 0 only) intentionally oversamples discordant/failing items (`20` `dev_math` prompts/model), so raw error frequencies are NOT population prevalence rates.

---

## 4. Human Validation CLI, Lock-Before-Reveal Scoring & Conditional Scaling Gate

- **Clean Blinded Human Packet & Verified Pro Overlap:** `artifacts/mechanistic_audit/human_check_30.jsonl` (`30` items: `20` `dev_math` + `10` `val160_v2`, SHA-256 `00ebb26c...`; strictly blinded). **Verified overlap with Pro-50 = `30/30` (100%)**: exact denominators are **Human vs Flash `N=30`**, **Human vs Pro ITT `N=30`**, and **Human vs Pro parsed-pair `N=27`** (`3` Pro length truncations inside the 30 items). Note coverage caveat: `0/30` items carry Flash labels `algebraic_manipulation`, `loop_degeneration`, or `format_box_failure`.
- **Local Blinded Review Tool (`scripts/edgethink/human_check_review.py`):**
  - Terminal CLI (one problem/trajectory at a time, save/resume, zero model/LLM/gold reveal): `python scripts/edgethink/human_check_review.py`
  - Optional localhost-only browser UI: `python scripts/edgethink/human_check_review.py --ui web --port 8765`
  - Lock completed 30/30 labels BEFORE revealing Flash/Pro results: `python scripts/edgethink/human_check_review.py --lock`
  - Score locked human labels vs Flash & Pro (`--score-human-check` refuses unlocked/tampered files): `python scripts/edgethink/mechanistic_error_audit.py --score-human-check`
- **Do NOT scale yet (`scaling_authorized: false`).** Do **NOT** automatically scale solely because aggregate human-vs-Flash κ exceeds `0.75`. Scale ONLY after the owner completes & locks `human_check_30`, verifies aggregate κ >= `0.75` (or coarse κ >= `0.80`) **AND verifies class-specific reliability, annotation quality, and privacy compliance**, and issues separate explicit authorization.
- **Measured-Token Full-Archive Scaling Costs (Validated `DeepSeek-V4.1-Flash` on Baseten Model APIs ONLY; `$0.00` HF / `$0.00` Modal; `$98.48` Baseten API balance remaining):**
  - All 7-model `dev_math` (`2,850` trajectories): **`$7.10`** on `DeepSeek-V4.1-Flash` (or **`$2.28`** on `DeepSeek-V4-Flash-0731`).
  - All 7-model `dev_math` + `val160_v2` (`3,490` trajectories): **`$8.53`** on `V4.1-Flash` (**`$2.72`** on `V4-Flash-0731`).
  - Full 7-model reasoning archive (`8,050` trajectories: `2,850` `dev_math` + `4,560` `MMLU-Pro` + `640` `val160_v2`): **`$17.35`** on `V4.1-Flash` (**`$5.27`** on `V4-Flash-0731`).
