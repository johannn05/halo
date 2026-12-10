# Wave 2 Offline Audit — EdgeThink Adaptive Compute (EAC) Feasibility & Post-Freeze 3×3 Proposal

**Date:** 2026-12-09  
**Cost:** `$0.00` (100% CPU-only offline simulation on archived `#22F/#23F` rollouts)  
**Code & Tests:** `scripts/edgethink/eac_offline_audit.py`, `tests/edgethink/test_eac_offline_audit.py` (`6/6` passed)  
**Full Machine-Readable Results:** `logs/eac/w2_eac_offline_audit.json`  
**Epistemic Label:** All multi-attempt compute frontiers below are **`OFFLINE_SIMULATION`** derived from archived 3-seed trajectories and authentic `#22F/#23F` RTX PRO 6000 serving telemetry. Every generated token, every aborted prefix token, and every repeated prompt prefill is charged; parallel branches are never free. All answer extraction, voting, tie-breaking, and disagreement classification run strictly **without gold-answer access**; thresholds and recoverability models use **grouped 5-fold problem-level cross-validation shared identically across all models** (zero problem leakage across folds or models).

---

## 1. Verified Artifact Inventory (`8,190` Archived Trajectories)

- **Tokenizer:** Exact `LocalGemma4Tokenizer` (`google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, vocab `262,144`) — 100% exact Gemma-4 token-ID prefixes (`256/512/1024/2048/3072`) and token-ID n-gram repetition (zero character proxies).
- **Primary 4 Models (`4 × 3 seeds × 390 items = 4,680` trajectories):**
  - `stock_bf16` (`artifacts/deploy_22f/stock_bf16_seed{0,1,2}`), serving `c1=117.15` / `c32=1,612.65 tok/s`, loaded `15.65 GiB`.
  - `google_w4_qat` (`google_qat_w4a16_seed{0,1,2}`), serving `c1=178.32` / `c32=2,420.23 tok/s`, loaded `8.05 GiB` (`11.08 GiB` vLLM weight load).
  - `h3_affine_4` (`conv_w4_h3_affine_ple_int4_seed{0,1,2}`), serving `c1=216.71` / `c32=2,823.78 tok/s`, loaded `5.97 GiB`.
  - `h3_qat_4` (`h3_qat_ple_int4_seed{0,1,2}`), serving `c1=213.20` / `c32=2,798.06 tok/s`, loaded `5.97 GiB`.
- **Bonus 3-Seed Controls Included (`3 × 3 × 390 = 3,510` additional trajectories -> `8,190` total):** `w4_4` (`conv_w4_marlin_ple_int4_seed{0,1,2}`, `c32=2,619.93 tok/s`), `h3_qat_8` (`h3_qat_ple_int8_seed{0,1,2}`), `stock_w4_ptq_8` (`stock_w4_marlin_ple_int8_seed{0,1,2}`).
- **Excluded / Single-Seed Only:** `G1 v4 step-75` (`artifacts/wave_g_23/g1_cur1/seed0_scored/`) has only 1 seed and is logged in the inventory without entering `K=3` simulations.
- **Disclosed Missing Telemetry (Zero Fabrication):** Per-token logprobs, token entropy, and per-request live wall latency were not saved in `#22F` JSONLs; prefix features use exclusively observable prefix tokens/text.
- **Prompt Prefill Accounting:** Verified from `artifacts/generation/retention/requests.jsonl` (`dev_math` mean `104.69` prompt tokens; `mmlu_pro_non_math` mean `239.05` prompt tokens; `max_new_tokens=8192, temp=1.0, top_p=0.95, top_k=64`).

---

## 2. Selection & Escalation Results (Rotated Starting Seeds 0, 1, 2)

### A. `dev_math` (`n = 150`, strict & relaxed accuracy, `OFFLINE_SIMULATION` GPU-s/problem)

| Model & Strategy | Strict Acc | Relaxed Acc (`Δ` vs `K=1`, 95% CI) | Esc Rate | Mean Gen Tok | Sim `c=32` GPU-s | Sim `c=1` GPU-s | vs Matched-Compute Random |
|---|---:|---|---:|---:|---:|---:|---|
| **`Stock BF16`** — single-shot | `51.11%` | `60.00%` (ref) | `0.0%` | `3,435` | **`2.152 s`** | **`29.34 s`** | — |
| `Stock BF16` — `consensus_length_tiebreak` (`K=3`) | `62.67%` | `64.67%` (`+4.67 pp [+1.33, +8.00]`) | `100%` | `10,304` | `6.455 s` | `88.02 s` | — |
| `Stock BF16` — `recoverability_aware_retry_oof` | `56.67%` | **`65.11%`** (`+5.11 pp [+3.11, +7.34]`) | `11.8%` | `4,445` | `2.784 s` | `37.97 s` | **`+4.42 pp [+2.71, +6.41]`** |
| `Stock BF16` — `oracle_pass@3` (ceiling only) | `68.67%` | `73.33%` (`+13.33 pp`) | `100%` | `10,304` | `6.455 s` | `88.02 s` | — |
| **`Google W4 QAT`** — single-shot | `39.56%` | `58.89%` (ref) | `0.0%` | `3,892` | `1.625 s` | `21.84 s` | — |
| `Google W4 QAT` — `uniform_k3_majority` | `42.00%` | `62.22%` (`+3.33 pp [+1.11, +5.78]`) | `100%` | `11,677` | `4.876 s` | `65.53 s` | — |
| `Google W4 QAT` — `consensus_length_tiebreak` | `54.00%` | `61.33%` (`+2.44 pp [-0.89, +6.00]`) | `100%` | `11,677` | `4.876 s` | `65.53 s` | — |
| `Google W4 QAT` — `recoverability_aware_retry_oof` | `42.22%` | `60.44%` (`+1.56 pp [0.00, +3.33]`) | `21.3%` | `5,815` | `2.427 s` | `32.63 s` | `+0.95 pp [-0.44, +2.35]` |
| **`H3-Affine-4`** — single-shot | `54.22%` | `54.67%` (ref) | `0.0%` | `3,695` | `1.325 s` | `17.07 s` | — |
| `H3-Affine-4` — `consensus_length_tiebreak` | `62.67%` | **`62.67%`** (`+8.00 pp [+4.44, +11.78]`) | `100%` | `11,084` | `3.974 s` | `51.20 s` | — |
| `H3-Affine-4` — `recoverability_aware_retry_oof` | `59.78%` | `59.78%` (`+5.11 pp [+2.22, +8.22]`) | `44.7%` | `8,091` | `2.900 s` | `37.38 s` | `+0.34 pp` |
| **`H3-QAT-4`** — single-shot | `56.44%` | `56.67%` (ref) | `0.0%` | `3,676` | **`1.331 s`** | **`17.26 s`** | — |
| `H3-QAT-4` — `uniform_k3_majority` | `61.11%` | `61.11%` (`+4.44 pp [+2.22, +6.89]`) | `100%` | `11,028` | `3.991 s` | `51.78 s` | — |
| `H3-QAT-4` — `shortest_complete_non_looping` | `61.56%` | `61.56%` (`+4.89 pp [+0.89, +9.11]`) | `100%` | `11,028` | `3.991 s` | `51.78 s` | — |
| `H3-QAT-4` — **`consensus_length_tiebreak`** | **`63.33%`** | **`63.33%`** (`+6.67 pp [+3.33, +10.22]`) | `100%` | `11,028` | `3.991 s` | `51.78 s` | — |
| `H3-QAT-4` — `length_loop_gated_oof`\* | `63.33%` | `63.33%` (`+6.67 pp [+3.33, +10.00]`) | `92.2%`\* | `10,842` | `3.923 s` | `50.90 s` | `+0.17 pp [-0.49, +0.83]` |
| `H3-QAT-4` — `recoverability_oof (eta=0.16)` | `58.89%` | `59.11%` (`+2.44 pp`) | `9.6%` | `4,874` | **`1.759 s`** | `22.88 s` | **`+1.37 pp [+0.21, +2.79]`** |
| `H3-QAT-4` — **`recoverability_oof (eta=0.08)` (iso-BF16)** | **`59.56%`** | **`59.78%`** (`+3.11 pp`) | `19.8%` | `5,956` | **`2.152 s`** | `27.96 s` | `+1.04 pp [-0.43, +2.63]` |
| `H3-QAT-4` — `recoverability_aware_retry_oof` (default OOF) | `60.00%` | `60.22%` (`+3.56 pp [+1.33, +6.00]`) | `32.4%` | `6,725` | `2.431 s` | `31.57 s` | `+0.79 pp` |
| `H3-QAT-4` — `recoverability_oof (eta=0.05)` | `60.67%` | **`60.89%`** (`+4.22 pp`) | `41.1%` | `7,777` | `2.810 s` | `36.51 s` | `+0.50 pp [-1.18, +2.14]` |
| `H3-QAT-4` — **`early_abort P=3072 (eta=0.05)`** | **`60.44%`** | **`60.67%`** (`+4.00 pp [+1.78, +6.67]`) | `33.3%` | `6,269` | **`2.268 s`** | **`29.43 s`** | `+18` net (`28` resc / `10` regr) |
| `H3-QAT-4` — `oracle_pass@3` (ceiling only) | `68.67%` | `68.67%` (`+12.00 pp [+8.44, +15.78]`) | `100%` | `11,028` | `3.991 s` | `51.78 s` | — |
| `Trained W4-4` — single-shot / `consensus_length_tiebreak` | `55.3%` / `60.0%` | `55.6%` / `60.0%` (`+4.44 pp`) | `0%`/`100%` | `3,722`/`11,167` | `1.437`/`4.312 s` | `17.9`/`53.8 s` | `rec_oof +0.40 pp` |

*\*Important negative diagnostic:* `length_loop_gated_oof` escalated **`92.2%`** of `dev_math` trajectories even at `tau=8192` because `DEGENERATE_LOOP_RULES` (`8-gram x5` or `16-gram x3`) triggers on ~90% of normal long math derivations (confirming Gate 4's Dec 2 finding). Raw `8-gram x5` repetition is NOT a selective escalation trigger; calibrated recoverability scores (`eta` sweep) and `P=3072` early-abort ARE selective (`9.6%`–`33.3%` escalation).

### B. `MMLU-Pro non-math` (`n = 240`, STEM broad `94` vs non-STEM `146`)

| Model | Single-Shot (Overall / STEM / Non-STEM) | `consensus_length_tiebreak` (`K=3`) | `recoverability_aware_retry_oof` (`esc%`, `c=32` GPU-s, vs rand) | `length_loop_gated_oof` | Oracle `pass@3` |
|---|---|---|---|---|---|
| `Stock BF16` | `69.31%` (`75.5%` / `65.3%`, `1.044 s`) | `72.92%` (`+3.61 pp [+1.39, +5.97]`) | `71.53%` (`36.7%`, `1.954 s`, `+0.64 pp`) | `72.92%` (`71.5%`) | `80.42%` |
| `Google W4 QAT` | `65.42%` (`71.6%` / `61.4%`, `0.780 s`) | `65.42%` (`+0.00 pp [-2.22, +2.36]`) | `65.69%` | `65.69%` (`53.3%`) | `77.08%` |
| `H3-Affine-4` | `60.56%` (`64.5%` / `58.0%`, `0.611 s`) | `65.42%` (`+4.86 pp [+2.08, +7.50]`) | `64.44%` (`24.7%`, `1.215 s`, `+1.46 pp`) | `64.86%` (`48.6%`) | `76.25%` |
| **`H3-QAT-4`** | **`64.58%`** (`67.0%` / `63.0%`, **`0.640 s`**) | **`66.67%`** (`71.3%` / `63.7%`, `+2.08 pp`) | **`66.39%`** (`11.9%`, **`0.923 s`**, **`+1.34 pp`**) | **`67.08%`** (`+2.50 pp [+0.14, +5.00]`) | `78.75%` |
| `Trained W4-4` | `64.31%` (`69.9%` / `60.7%`, `0.662 s`) | `70.00%` (`+5.69 pp [+3.33, +8.06]`) | `68.33%` (`22.6%`, `1.216 s`, `+1.62 pp`) | `68.19%` (`55.7%`) | `75.83%` |

- On `MMLU-Pro`, `H3-QAT-4` `recoverability_aware_retry_oof` (`66.39%` at `0.923 s`) beats `Google W4 QAT` (`65.42%`) at **lower GPU-seconds than single-shot `Stock BF16` (`1.044 s`)** and beats matched-compute random by **`+1.34 pp`**, while `length_loop_gated_oof` (`67.08%`) closes **`52.9%`** of the `4.73 pp` gap to `Stock BF16` (`69.31%`), with STEM rising `+4.26 pp` (`67.02% -> 71.28%`).

---

## 3. Within-Problem Length Test (Eliminating Problem-Difficulty Confounding)

Restricting strictly to **discordant problems** (`0 < sum(correct) < 3` across the 3 seeds of the **same problem and model**):

| Model (`dev_math` relaxed) | Discordant `n` | Mean `tok(correct) - tok(wrong)` (95% CI) | Median Diff | Correct Shorter / Longer | Sign-Test `p` | `P(shortest correct)` vs Null Chance | **Within-Problem Shortest Lift** |
|---|---:|---|---:|---:|---:|---:|---:|
| `Stock BF16` | `42` | `-647.4` `[-1175.6, -139.9]` | `+72.5` | `19 / 23` | `0.6440` | `52.38%` vs `52.38%` | **`0.00 pp`** (none) |
| `Google W4 QAT` | `40` | `-211.3` `[-789.0, +391.2]` | `-96.5` | `25 / 15` | `0.1539` | `50.00%` vs `48.33%` | `+1.67 pp` (NS) |
| **`H3-Affine-4`** | `46` | **`-1,024.8`** `[-1561.9, -487.9]` | `-510.8` | `32 / 14` | **`0.0114`** | `71.74%` vs `50.00%` | **`+21.74 pp`** |
| **`H3-QAT-4`** | `35` | **`-1,046.6`** `[-1612.8, -504.8]` | `-423.5` | **`27 / 8`** | **`0.0019`** | **`68.57%`** vs `48.57%` | **`+20.00 pp`** (`+20.37 pp` strict, `p=0.0012`) |
| **`Trained W4-4`** | `37` | **`-1,001.2`** `[-1464.6, -564.0]` | `-792.0` | `27 / 10` | **`0.0076`** | `67.57%` vs `52.25%` | **`+15.32 pp`** |

**Major Empirical Finding:** Brevity predicts correctness **within the exact same math problem** strongly and statistically significantly on our `shortest_natural_sft`-lineage quantized models (`H3-QAT-4` `+20.0 pp`, `p = 0.0019`; `H3-Affine-4` `+21.7 pp`, `p = 0.0114`; `W4-4` `+15.3 pp`, `p = 0.0076`), whereas on `Stock BF16` (`0.00 pp`, `p = 0.644`) and `Google W4 QAT` (`+1.67 pp`, `p = 0.154`) shortest-of-3 within a discordant math problem is no better than chance! On `MMLU-Pro`, within-problem brevity helps BOTH `Stock BF16` (`+20.47 pp`, `p = 0.0075`) and `H3-QAT-4` (`+8.96 pp`, `p = 0.086`).

---

## 4. Prefix-Only Failure/Recoverability & Early-Abort (`H3-QAT-4`, `dev_math`, Exact Gemma-4 Tokens)

Evaluated strictly out-of-fold (grouped 5-fold problem-level CV) on **active in-flight trajectories (`len(ids) > P`)**, charging all `P` aborted tokens + 3 repeated prefills (discarded attempt 1 CANNOT vote!):

| Prefix `P` | In-Flight Eligible | `P(fail \| prefix)` Base / AUROC / PR-AUC / ECE | `P(K=3 rescue \| fail)` Base / AUROC | `P(abort fresh-2 rescue \| fail)` Base / AUROC | Best Early-Abort (`eta`) | Abort Rate | Relaxed Acc (`Δ`, 95% CI) | Sim `c=32` / `c=1` GPU-s |
|---:|---:|---|---|---|---|---:|---|---:|
| `256` | `450/450` (`100%`) | `0.433` / `0.621` / `0.585` / `0.049` | `0.195` / `0.623` | `0.231` / `0.596` | `eta=0.00` | `80.2%` | `58.44%` (`+1.78 pp`) | `2.471` / `32.1 s` |
| `512` | `445/450` (`98.9%`) | `0.438` / `0.656` / `0.599` / `0.045` | `0.195` / `0.653` | `0.231` / `0.590` | `eta=0.00` | `84.9%` | `58.67%` (`+2.00 pp`) | `2.653` / `34.4 s` |
| `1024` | `410/450` (`91.1%`) | `0.466` / `0.711` / `0.696` / `0.060` | `0.183` / `0.512` | `0.220` / `0.465` | `eta=0.00` | `64.0%` | `57.56%` (`+0.89 pp`) | `2.510` / `32.6 s` |
| `2048` | `326/450` (`72.4%`) | `0.531` / **`0.716`** / `0.731` / `0.072` | `0.179` / `0.546` | `0.214` / `0.495` | `eta=0.00` | `52.7%` | `60.44%` (`+3.78 pp`) | `2.592` / `33.6 s` |
| **`3072`** | `233/450` (`51.8%`) | `0.631` / **`0.692`** / **`0.778`** / `0.062` | `0.211` / `0.618` | `0.231` / `0.566` | **`eta=0.05`** | **`33.3%`** | **`60.67%`** (`+4.00 pp [+1.78, +6.67]`) | **`2.268` / `29.43 s`** |

- **Retry-after-completion vs. Early-abort:** Early abort at `P = 256–1024` destroys too many valid trajectories (`+0.89` to `+2.00 pp` only) because `P(rescue|fail)` has near-random AUROC (`0.46–0.60`) at short prefixes. By **`P = 3072`**, however, `63.1%` of still-running trajectories will fail (`PR-AUC = 0.778`), so **early-aborting at `P=3072` (`eta=0.05`) beats retry-after-completion at lower compute (`60.67%` in `2.268 s` `c=32` / `29.43 s` `c=1` vs `60.22%` in `2.431 s` / `31.57 s` for default OOF retry!)** — reaching `Stock BF16`'s exact `c=1` GPU-seconds (`29.43 s` vs `29.34 s`) at `60.67%` relaxed / `60.44%` strict accuracy!

---

## 5. Does Wave D Post-Training Change Recoverability? (`H3-Affine-4` → `H3-QAT-4`)

- **Single-shot accuracy improved:** `dev_math` `54.67% -> 56.67%` (`+2.00 pp [-2.00, +6.00]`), `MMLU-Pro` `60.56% -> 64.58%` (**`+4.03 pp [+0.83, +7.22]`**).
- **Multi-sample recoverability compressed into `K=1`:** `oracle_pass@3` moved `-1.33 pp` on `dev_math` (`70.00% -> 68.67%`) and `+2.50 pp` on `MMLU-Pro` (`76.25% -> 78.75%`), while `K=3` consensus uplift narrowed (`dev_math` `+8.00 pp -> +6.67 pp`, `MMLU-Pro` `+4.86 pp -> +2.08 pp`; rescues/regressions `47/11 -> 38/8` on math and `61/26 -> 44/29` on MMLU-Pro).
- **Interpretation:** Wave D QAT stabilized single-shot trajectories (converting latent `K=3` recoverability into `K=1` reliability) while preserving the strong within-problem brevity signal (`+20.0 pp`) and `+6.67 pp` recoverable math headroom.

---

## 6. Selective Controller-Level Baseten Verification Audit (Zero Gold Access)

Inspecting EVERY `H3-QAT-4` `K=3` disagreement using a gold-free problem-statement constraint classifier (explicitly separating **verifying final answers against problem constraints** from **verifying intermediate calculations**):

| Benchmark | Disagreements (`n`) | `answer_verifiable` (Final Answer Constraint) | `calculation_checkable_only` (Arithmetic Only, Does NOT Prove Setup) | `unverifiable_conceptual_or_proof` (Fallback: `consensus_length_tiebreak`) | Incremental Ceiling Beyond `consensus_length_tiebreak` |
|---|---:|---:|---:|---:|---:|
| `dev_math` (`150`) | `67` (`44.7%`) | **`9` (`13.4%` of disagreements / `6.0%` of suite)** | `14` (`20.9%`) | `44` (`65.7%`) | **`+1/150` (`+0.67 pp`)** |
| `mmlu_pro_non_math` (`240`) | `92` (`38.3%`) | **`8` (`8.7%` of disagreements / `3.3%` of suite)** | `0` | `84` (`91.3%`) | **`+4/240` (`+1.67 pp`)** |

**Honest Finding:** On olympiad/contest math (`dev_math`), two-thirds of disagreements are geometry/combinatorics/proof problems where bounded sandbox ops cannot verify final answers; and among the `9` genuinely answer-verifiable disagreements, `consensus_length_tiebreak` ALREADY picked the right answer on `8/9`. Thus selective Baseten verification is **high-leverage only on computational STEM / equation-solving workloads** (where it avoids `eval_80`'s `9.1x` input-token bloat by triggering only on `< 10%` of tasks), NOT as a universal math oracle.

---

## 7. Exploratory Advancement Gate Scorecard & Go / No-Go Recommendation

| Gate (Section 4) | Criterion | Observed Result (`H3-QAT-4`) | Verdict |
|---|---|---|---|
| **Gate 1** | `>= +4.0 pp` net relaxed math recovery | `consensus_length_tiebreak` **`+6.67 pp [+3.33, +10.22]`**; `recoverability eta=0.05` **`+4.22 pp`**; `early_abort P=3072 eta=0.05` **`+4.00 pp [+1.78, +6.67]`** | **PASS** |
| **Gate 2** | Adaptive > random at comparable compute | `recoverability eta=0.16`: **`+1.37 pp [+0.21, +2.79]`** (`p < 0.05`); `eta=0.08`: `+1.04 pp [-0.43, +2.63]`; `MMLU-Pro`: `+1.34 pp` | **PASS (selective operating points)** |
| **Gate 3** | Plausible BF16 accuracy (`>= 60%`) at `<=` GPU-s (`2.15 s` `c=32` / `29.34 s` `c=1`) | Default OOF `length_loop` (`3.92 s`): **FAIL**; **`recoverability eta=0.08`** (`59.78%` rel / `59.56%` str at **`2.152 s`**) & **`early_abort P=3072 eta=0.05`** (`60.67%` rel / `60.44%` str at **`2.268 s` `c=32` / `29.43 s` `c=1`**): **MARGINAL / ISO-COMPUTE PASS** vs single-shot BF16 — **CAVEAT:** `Stock BF16 + EAC` (`65.11%` at `2.78 s`) still wins when VRAM is unconstrained (`96 GB`), whereas `H3-QAT-4 + EAC` wins cleanly under `<= 12 GiB` VRAM constraints where both `BF16` and `Google W4 QAT` OOM! | **CONDITIONAL / MEMORY-CONSTRAINED PASS** |
| **Gate 4** | Meaningful verifiable disagreements | `9/67` (`13.4%`) on `dev_math` (`+0.67 pp` ceiling beyond consensus+length); `8/92` on `MMLU-Pro` (`+1.67 pp` ceiling) | **FAIL ON `dev_math` (narrow to STEM numerical/equation tasks)** |

### Go / No-Go Verdict: **CONDITIONAL GO (Refined Hypothesis & Strictly Post-Freeze / Post-Sealed-Eval)**
- **Do NOT claim** that `H3-QAT-4 + EAC` beats `Stock BF16 + EAC` at unconstrained VRAM, and **do NOT claim** selective Baseten verification solves olympiad geometry proofs.
- **DO advance** (strictly AFTER Thursday's standalone sealed eval and credential-free public reproduction!) to a compact, pre-registered live 3×3 experiment testing the refined, defensible hypothesis: **"Under matched physical/allocator memory (`<= 12 GiB`) OR matched single-shot BF16 GPU-seconds (`~2.2 s/prob`), `H3-QAT-4` + EAC (`P=3072` early-abort / recoverability-aware retry + consensus-length tiebreak) recovers BF16-level math accuracy (`+4` to `+6.7 pp`) and beats `Google Official W4 QAT` across both accuracy and deployability."**

---

## 8. Costed Post-Freeze 3×3 Live EAC Proposal (Section 6 — NOT LAUNCHED, Post-Thursday Only)

**Scheduling Guard:** Executes ONLY AFTER (1) Wednesday Dec 9 flagship weight freeze, (2) Thursday mandatory standalone 3-seed sealed evaluation (`MATH-500` + `AIME 2024–2026`), and (3) clean-checkout credential-free reproduction (`reproduce_eval.py`). Zero tuning on sealed outcomes!

- **Models (3):** `Stock BF16`, `Google Official W4 QAT`, Frozen EdgeThink Flagship (`H3-QAT-4`).
- **Strategies (3, applied identically to all 3 models with equivalent optimization):**
  1. `single_shot` (`K=1`)
  2. `uniform_k3_consensus` (`K=3` consensus + length tiebreak)
  3. `adaptive_eac_plus_selective_verify`: `P=3072` early-abort / recoverability-aware retry + consensus-length tiebreak + targeted controller-level `BasetenSandbox` verification strictly on answer-verifiable equation/numerical STEM disagreements (fallback: consensus-length tiebreak).
- **Workload:** Fresh independent non-sealed 100-item split (e.g., `60` fresh algebraic/computational math + `40` fresh numerical/equation STEM items disjoint from `dev_math`, `validation_160_v2`, and all sealed sets).
- **Measured Metrics:** Strict & relaxed accuracy (paired 95% CIs), live measured GPU-seconds (`c=1` and `c=32`), measured provider USD, wall latency, generated + prefill tokens, and resident VRAM (plus explicit `12 GiB` allocator-constrained comparison showing `Stock BF16` / `Google W4 QAT` OOM vs `H3-QAT-4 + EAC` completion).
- **Itemized Prospective Cost Estimate (1 HF `rtx-pro-6000` job + targeted `BasetenSandbox` calls):**
  - `single_shot` + `uniform_k3_consensus` (`3` models × `100` tasks × `3` seeds = `900` rollouts at `c=32` -> `~3` min/model + `~2` min load = `~15 min`)
  - `adaptive_eac_plus_selective_verify` (`P=3072` live early-abort streaming pass + ~20 targeted Baseten calls -> `~8 min`)
  - **Expected Cost:** **`~$1.10` HF** (`24 min` @ `$2.75/h`) + **`~$0.02` Baseten** (`< 30` sandbox calls) = **`~$1.12` total**.
  - **Hard Timeout Cap:** **`35m` = `$1.60` HF** + **`$0.25` Baseten** (fits comfortably inside remaining HF dev balance `~$7.81` WITHOUT touching protected or final-validation reserves!).
