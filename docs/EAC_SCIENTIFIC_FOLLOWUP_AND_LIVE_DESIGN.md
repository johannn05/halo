# EAC Scientific Follow-Up, Individual Policy Gate Scorecard & Refined Live Experimental Design

**Date:** 2026-12-09  
**Cost:** `$0.00` (CPU-only analysis of `8,190` archived `#22F/#23F` trajectories; zero live EAC jobs launched)  
**Code & Artifacts:** `scripts/edgethink/eac_scientific_followup.py`, `logs/eac/w3_eac_scientific_followup.json`, `tests/edgethink/test_eac_scientific_followup.py`  
**Epistemic Label:** Every multi-attempt GPU-second, latency, and dollar estimate in Sections 1–2 is explicitly **`OFFLINE_SIMULATION`** derived from archived 3-seed trajectories and measured RTX PRO 6000 serving telemetry (`c=1` and `c=32`), charging all generated tokens, aborted prefix tokens, and repeated prompt prefills. **No gates are pooled across different operating points.**

---

## 1. Mechanistic & Confounder Decomposition of the `+20 pp` Within-Problem Brevity Signal

Using all 7 archived 3-seed models (`4` `shortest_natural_sft`-lineage models vs `3` non-SFT baselines) on `dev_math` (`n = 150`, relaxed math as primary reasoning metric; strict math separated):

### A. Lineage vs. Quantization, Completion Status, Formatting, and Difficulty

| Model (Lineage) | All Discordant Relaxed (`n`, lift, 95% CI, sign `p`) | All Discordant Strict (`n`, lift) | **Complete Non-Truncated Only** (`n`, lift, 95% CI, mean `Δtok`) | **All-Boxed Complete** (`n`, lift) | **Fixed-Effects Conditional Logit `log_tokens` Coef (95% CI)**\* |
|---|---:|---:|---|---|---|
| `Stock BF16` (non-SFT) | `42`, `0.00 pp [-14.3, +14.3]`, `p=0.644` | `55`, `-1.21 pp` | `19`, `+7.02 pp [-10.5, +24.6]`, `-26 tok` | `14`, `+9.52 pp` | `-0.245 [-0.890, +0.577]` (NS) |
| `Google W4 QAT` (non-SFT) | `40`, `+1.67 pp [-14.2, +16.7]`, `p=0.154` | `63`, `+2.65 pp` | `29`, `-3.45 pp [-21.8, +14.9]`, `+406 tok` | `12`, `-5.56 pp` | `+0.248 [-0.756, +0.891]` (NS) |
| `Stock W4 PTQ-8` (non-SFT) | `44`, `+1.52 pp [-12.9, +15.9]`, `p=0.291` | `47`, `-0.71 pp` | `31`, `+2.15 pp [-14.0, +18.3]`, `-331 tok` | `13`, `+2.56 pp` | `-0.359 [-1.006, +0.259]` (NS) |
| **`H3-QAT-4`** (`shortest_natural_sft`) | **`35`, `+20.00 pp [+2.9, +35.3]`, `p=0.0019`** | `36`, `+20.37 pp` | **`26`, `+6.41 pp [-14.1, +25.6]`, `-539 tok` (`[-1098, -34]`)** | `26`, `+6.41 pp` | **`-0.990 [-2.046, -0.143]` (SIG)** |
| **`H3-Affine-4`** (`shortest_natural_sft`) | **`46`, `+21.74 pp [+9.4, +33.3]`, `p=0.0114`** | `47`, `+20.57 pp` | **`33`, `+15.15 pp [+1.0, +28.3]`, `-312 tok`** | `31`, `+16.13 pp` | **`-0.791 [-1.671, -0.154]` (SIG)** |
| **`Trained W4-4`** (`shortest_natural_sft`) | **`37`, `+15.32 pp [+1.8, +28.8]`, `p=0.0076`** | `37`, `+13.51 pp` | **`27`, `+11.11 pp [-4.9, +25.9]`, `-741 tok` (`p=0.019`)** | `26`, `+10.26 pp` | **`-1.067 [-2.187, -0.356]` (SIG)** |
| `H3-QAT-8` (`shortest_natural_sft`, INT8 PLE) | `46`, `+5.07 pp [-9.4, +18.8]`, `p=0.184` | `47`, `+6.38 pp` | `36`, `-1.85 pp [-18.5, +14.8]`, `-284 tok` | `36`, `-1.85 pp` | `-0.106 [-0.853, +0.406]` (NS) |

*\*Pairwise conditional logistic regression with problem fixed effects eliminated identically, simultaneously controlling for `log_tokens`, `truncated`, `degenerate_loop`, `has_boxed`, and `thought_closed` (1,000 problem-cluster bootstrap resamples).*

### B. Key Mechanistic Conclusions (Confounders Explicitly Separated)
1. **NOT driven by quantization alone:** Quantized non-SFT models (`Google Official W4 QAT` `+1.67 pp`, `Stock W4 PTQ-8` `+1.52 pp`) behave identically to `Stock BF16` (`0.00 pp`) and show zero significant `log_tokens` coefficient once truncation is controlled.
2. **Partially—NOT wholly—driven by truncation avoidance:** Conditioning strictly on complete, non-truncated, thought-closed discordant items cuts the mean `shortest_natural_sft` lineage lift roughly in half (**`+15.53 pp -> +7.71 pp`** vs non-SFT **`+1.06 pp -> +1.91 pp`**; on `H3-QAT-4`, `+20.00 pp -> +6.41 pp [-14.1, +25.6]`, though mean length difference remains `-538.9 tok [-1097.6, -33.9]` and `18/8` shorter, `p=0.076`). Thus **roughly two-thirds of `H3-QAT-4`'s headline `+20 pp` shortest-of-3 lift comes from avoiding truncated/runaway derivations, while a real residual within-problem brevity effect survives simultaneous confounder control** (`log_tokens` fixed-effects logit significantly negative on all three INT4-PLE `shortest_natural_sft` models: `H3-QAT-4 -0.990`, `H3-Affine-4 -0.791`, `W4-4 -1.067`, and on zero non-SFT baselines).
3. **Why `shortest_natural_sft` + INT4 PLE shows it:** `shortest_natural_sft` specifically supervised models on the **shortest verified natural-length derivation** per problem, teaching a bimodal length distribution: confident paths terminate concisely (`< 3,000` tok), whereas uncertain paths wander into long revision tails even when they eventually terminate before `8,192`. Notably, `H3-QAT-8` (INT8 PLE, same SFT lineage) shows a weaker, non-significant lift (`+5.07 pp` all, `-1.85 pp` complete), tempering any claim that `shortest_natural_sft` uniformly produces `+20 pp` across all PLE precisions.
4. **Formatting vs. reasoning separation:** On `H3-QAT-4`, strict and relaxed lifts are almost identical (`+20.37 pp` strict vs `+20.00 pp` relaxed; all `26/26` non-truncated discordant items are already boxed), confirming the signal is **not** a `\boxed{}` formatting artifact. On `Stock BF16` (`77.1%` boxed) and `Google W4 QAT` (`60.4%` boxed), `K=3` selection produces large strict-only formatting gains (`+11.56 pp` strict vs `+4.67 pp` relaxed on BF16; `+14.44 pp` strict vs `+2.44 pp` relaxed on Google W4 QAT).
5. **Cross-model difficulty strata (`82` easy `>=67%`, `18` medium `33–67%`, `50` hard `<33%`):** On `Stock BF16`, easy items exhibit a *negative* brevity lift (`-22.22 pp`, `p=0.0013`—longer verification helps BF16), offset by `+38.89 pp` on medium items. On `H3-QAT-4`, brevity lift is positive across all three difficulty strata (`Easy +10.42 pp`, `Medium +25.00 pp`, `Hard +33.33 pp`), though stratum-level CIs cross zero due to small stratum `n` (`7–16`).
6. **Loop-detector limitation:** `DEGENERATE_LOOP_RULES` (`8-gram x5` / `16-gram x3`) flags `91.8%`–`94.2%` of normal long math derivations across all 7 models (`n=1..2` non-looping discordant items per model), confirming it is useless as a confounder control or escalation trigger.

---

## 2. Individual Single-Policy Gate Scorecard (`H3-QAT-4`, `dev_math`, `OFFLINE_SIMULATION`)

**Strict Rule: ZERO cross-policy gate pooling.** Every row below is one standalone operating point evaluated with **problem-cluster 95% CIs across repeated seeds (`n=150` clusters)** plus **nested grouped 5-fold CV** (outer fold selects threshold strictly on inner folds). Primary metric: **relaxed math** (`BF16 single-shot = 60.00%`, `sim c=32 = 2.152 s`, `sim c=1 = 29.34 s`).

| Single Policy (`H3-QAT-4`) | Relaxed Acc (`Δ` vs `K=1`, cluster 95% CI) | Strict Acc (`Δ` vs `K=1`) | Esc Rate | vs Matched-Compute Random (95% CI) | Sim `c=32` / `c=1` GPU-s | G1 (`>=+4pp`) | G2 (`>rand` pt / CI) | G3 (BF16 acc & `<=` GPU-s `c32`/`c1`) | **ALL 3 SIMULT.?** | LOO `n=149` `Δ` Bounds |
|---|---|---|---:|---|---:|:---:|:---:|:---:|:---:|---|
| `single_shot` | `56.67%` (ref) | `56.44%` (ref) | `0.0%` | `0.00` | `1.331` / `17.26 s` | — | — | — | — | `[56.38, 57.05%]` |
| `uniform_k3_majority` | `61.11%` (`+4.44 [+2.22, +6.89]`) | `61.11%` (`+4.67`) | `100%` | `-2.22 [-4.67, 0.00]` | `3.991` / `51.78 s` | PASS | FAIL / FAIL | FAIL / FAIL | **NO** | `[+4.03, +4.70]` |
| `shortest_complete_non_looping_k3` | `61.56%` (`+4.89 [+0.89, +9.11]`) | `61.56%` (`+5.11`) | `100%` | `-1.78 [-5.33, +1.56]` | `3.991` / `51.78 s` | PASS | FAIL / FAIL | FAIL / FAIL | **NO** | `[+4.47, +5.37]` |
| `consensus_length_tiebreak_k3` | **`63.33%`** (`+6.67 [+3.33, +10.22]`) | `63.33%` (`+6.89`) | `100%` | `0.00` (ref `K=3`) | `3.991` / `51.78 s` | PASS | — | FAIL / FAIL | **NO** | `[+6.26, +6.94]` |
| `recoverability_retry_oof (eta=0.00)` | `62.22%` (`+5.56 [+2.44, +8.89]`) | `62.22%` (`+5.78`) | `92.0%` | `-0.95 [-2.24, -0.02]` | `3.924` / `50.92 s` | PASS | FAIL / FAIL | FAIL / FAIL | **NO** | `[+5.15, +5.82]` |
| `recoverability_retry_oof (eta=0.05)` | `60.89%` (`+4.22 [+1.78, +6.89]`) | `60.67%` (`+4.22`) | `41.1%` | `+0.50 [-1.18, +2.14]` | `2.810` / `36.51 s` | PASS | PASS / FAIL | FAIL / FAIL | **NO** | `[+3.80, +4.47]` |
| `recoverability_retry_oof (eta=0.08)` | `59.78%` (`+3.11 [+1.11, +5.33]`) | `59.56%` (`+3.11`) | `19.8%` | `+1.04 [-0.43, +2.63]` | `2.152` / `27.96 s` | FAIL | PASS / FAIL | FAIL (`-0.22pp`) | **NO** | `[+2.68, +3.36]` |
| `recoverability_retry_oof (eta=0.12)` | `59.11%` (`+2.44 [+0.89, +4.22]`) | `58.89%` (`+2.44`) | `11.1%` | `+1.21 [-0.15, +2.77]` | `1.819` / `23.63 s` | FAIL | PASS / FAIL | FAIL (`-0.89pp`) | **NO** | `[+2.01, +2.68]` |
| `recoverability_retry_oof (eta=0.16)` | `59.11%` (`+2.44 [+1.11, +4.00]`) | `58.89%` (`+2.44`) | `9.6%` | **`+1.37 [+0.21, +2.79]`** | `1.758` / `22.84 s` | FAIL | **PASS / PASS** | FAIL (`-0.89pp`) | **NO** | `[+2.01, +2.46]` |
| **`recoverability_retry_nested_cv`**\* | `59.78%` (`+3.11 [+1.11, +5.33]`) | `59.56%` (`+3.11`) | `17.8%` | `+1.21 [-0.28, +2.83]` | **`2.087` / `27.11 s`** | FAIL | PASS / FAIL | FAIL (`-0.22pp`) | **NO** | `[+2.68, +3.36]` |
| `early_abort_P3072_oof (eta=0.00)` | `60.89%` (`+4.22 [+1.78, +6.89]`) | `60.67%` (`+4.22`) | `39.3%` | `+1.47 [-0.36, +3.53]` | `2.429` / `31.52 s` | PASS | PASS / FAIL | FAIL / FAIL | **NO** | `[+3.80, +4.47]` |
| **`early_abort_P3072_oof (eta=0.05)`** | **`60.67%`** (`+4.00 [+1.78, +6.67]`) | `60.44%` (`+4.00`) | `33.3%` | **`+1.65 [-0.14, +3.66]`** | `2.268` / `29.43 s` | **PASS** | **PASS / FAIL** | FAIL (`+5.4%` `c32`, `+0.3%` `c1`) | **NO** | `[+3.58, +4.25]` |
| `early_abort_P3072_oof (eta=0.10)` | `58.44%` (`+1.78 [+0.22, +3.56]`) | `58.22%` (`+1.78`) | `22.0%` | `+0.23 [-1.13, +1.70]` | `1.948` / `25.27 s` | FAIL | PASS / FAIL | FAIL (`-1.56pp`) | **NO** | `[+1.57, +2.01]` |
| **`early_abort_P3072_nested_cv`**\* | **`60.22%`** (`+3.56 [+1.56, +5.78]`) | `60.00%` (`+3.56`) | `30.9%` | `+1.34 [-0.22, +2.97]` | `2.216` / **`28.75 s`** | FAIL (`-0.44pp`) | PASS / FAIL | FAIL (`c32`) / **PASS (`c1`)** | **NO** | `[+3.13, +3.80]` |

*\*Nested CV selected `eta ∈ {0.08, 0.12}` across folds for retry and `eta ∈ {0.00, 0.08}` for `P=3072` early abort.*

### Honest Verdict on the Individual Policy Scorecard
- **No single operating point simultaneously passes all 3 gates (`all3_c32_point = []`, `all3_c32_ci95 = []`, `all3_c1_point = []`).**
- The **closest single operating point** is **`early_abort_P3072 (eta=0.05)`**: it passes Gate 1 (`+4.00 pp`, `60.67%` > BF16 `60.00%`) and point-beats matched-compute random (`+1.65 pp [-0.14, +3.66]`), missing BF16 single-shot GPU-s by only **`+0.116 s` (`+5.4%`) at `c=32`** and **`+0.092 s` (`+0.3%`) at `c=1`**. Under strict nested CV (`early_abort_P3072_nested_cv`), threshold selection costs `0.44 pp` (`+3.56 pp`, `60.22%`), passing `c=1` BF16 compute (`28.75 s <= 29.34 s`) while sitting `0.44 pp` short of Gate 1.
- **Implication for claims:** Do **NOT** claim that a single unconstrained EAC controller simultaneously clears all 3 gates on `dev_math`. The scientifically honest claim is that **`P=3072` early-abort and `recoverability` retry place `H3-QAT-4` at virtual iso-accuracy and virtual iso-compute with single-shot `Stock BF16` (`60.2%–60.7%` vs `60.0%` at `2.22–2.27 s` vs `2.15 s` `c=32`, `28.8–29.4 s` vs `29.3 s` `c=1`) while operating inside a `< 12 GiB` memory envelope (`5.97 GiB` loaded vs `15.65 GiB` BF16 / `11.08 GiB` Google W4 QAT)**!
- **Sensitivity to flagged `dev_math` item:** Preserving `n=150`, worst-case LOO `n=149` bounds across *every* possible single item shift single-shot accuracy by `<= 0.38 pp`, `K=3 CLT` by `<= 0.41 pp`, and `P=3072` by `<= 0.42 pp` (and owner adjudication confirmed the single flagged `dev_math` row is `template_similarity`, `same_answer_or_isomorphic: "no"`).

---

## 3. Refined Live EAC Experimental Design & Realistic Cost Model (`$0` Spent Tonight; Post-Thursday Only)

### A. Scheduling & Freeze Boundary
- **Strictly deferred until AFTER:** (1) Wednesday evening flagship weight freeze, (2) Thursday mandatory standalone 3-seed sealed evaluation (`MATH-500`, `AIME 2024–2026`), and (3) clean-checkout credential-free reproduction (`reproduce_eval.py`).
- **Controller weights and thresholds are FROZEN BEFORE observing any fresh live evaluation item** (fit exclusively on existing `dev_math` 3-seed trajectories, serialized as an immutable JSON spec hashed before launch).

### B. Fair 3-Model Comparison & Exact Policy Lineup
- **Models (3):** `Stock BF16`, `Google Official W4 QAT`, Frozen EdgeThink Flagship (`H3-QAT-4`). Identical prompts, decoding (`temp=1.0, top_p=0.95, top_k=64, max_tokens=8192`), and controller architecture across all 3 models (with each model using its own `dev_math`-calibrated logistic weights so no model is handicapped!).
- **Strategies (6 cleanly comparable arms, including mandatory selective-verification ablation):**
  1. `single_shot` (`K=1`, `seed=0`)
  2. `uniform_k3_consensus_length` (`K=3`, `seeds 0,1,2`, majority + length tiebreak)
  3. `matched_random_escalation` (random escalation at exact empirical compute/rate match, analytic + paired seed draw)
  4. `recoverability_retry` (`eta=0.08` frozen from nested CV, **NO tools**)
  5. **Arm 5a — `early_abort_P3072` controller ONLY (`eta=0.05` frozen, NO Baseten tools):** isolates pure adaptive controller + early-abort + consensus-length gains.
  6. **Arm 5b — `early_abort_P3072` + selective `BasetenSandbox` verification:** runs on the **exact same live `P=3072` trajectories as Arm 5a** and invokes bounded `BasetenSandbox` verification strictly on verifiable numerical/equation STEM disagreements (fallback to Arm 5a consensus-length on unverifiable items), cleanly decomposing **controller gain (`5a - 1`/`5a - 3`)** from **tool-verification gain (`5b - 5a`)** at zero redundant GPU cost!
- **Flagship transfer rule (critical):** All controller weights and thresholds above are calibrated on incumbent `H3-QAT-4` 3-seed trajectories. **If `G0 v5` is ever promoted to flagship, EAC policy calibration MUST be re-fit and re-audited on `G0 v5`'s 3-seed trajectories before any fresh live EAC run — do NOT assume incumbent `H3-QAT-4` controller parameters transfer unchanged.**

### C. Live `P=3072` Abort Mechanics & Shared-Attempt Validity
- **Exact native vLLM `0.32.0-1.3.0` implementation of `P=3072` early abort (zero runtime patches!):**
  - Instead of relying on fragile client-side SSE disconnects (whose KV teardown timing varies under batching), execute Attempt 1 in a **two-stage exact token-ID split** using `/v1/completions` with `enable_prefix_caching=True`:
    - **Stage 1a:** `max_tokens=3072` (`seed=0`). Any trajectory finishing `<= 3,072` tokens completes in Stage 1a with zero overhead (`~48%` of math items!).
    - **Stage 1b (only for `finish_reason == "length"` at `3,072`):** Extract exact prefix features on the `3,072` generated token IDs (CPU, `< 2 ms`).
      - If **DO NOT ABORT**: continue generation from exact `prompt_ids + prefix_3072_ids` for remaining `max_tokens=5120` (vLLM automatic prefix caching reuses the `3,072`-token KV cache -> near-zero re-prefill cost!).
      - If **ABORT**: discard Stage 1a cleanly (no wasted tokens beyond `3,072`!) and launch 2 fresh independent attempts (`seed=1, 2`, `max_tokens=8192`) in parallel!
- **Sharing compatible first-attempt (`seed=0`) trajectories between `single_shot`, `uniform_k3`, `recoverability_retry`, and `matched_random`:**
  - **Statistically valid AND reduces variance** (exact paired coupling on identical `seed=0` rollouts!) **ONLY IF** prompt, `temperature`, `top_p`, `top_k`, `seed=0`, and `max_tokens=8192` are 100% identical (note: `early_abort_P3072` runs its own dedicated live timed Stage 1a/1b pass so real wall-clock and GPU-seconds of two-stage prefix-cached continuation vs abort are **measured live, never simulated**!).

### D. Verified Bottom-Up Cost Model (Grounded in Measured `eval80_run1` Startups & Straggler-Inclusive Throughput)

Corrected from our earlier `1.8m` steady-state draft using **actual measured RTX PRO 6000 (`$2.75/h = $0.04583/min`) timings from `artifacts/verified_solver_23f/eval80_run1/report.json` and `wave_g_23` runs:**
- **Measured download + vLLM cold startup:** `Stock BF16 = 181.0 s (3.02 m)`, `Google W4 QAT = 177.8 s (2.96 m)`, `H3-QAT-4 = 193.8 s (3.23 m)` -> **`9.21 min` fixed startup overhead across 3 models** (plus `~1.0 m` container boot/bundle unpack = `10.2 m`, vs our earlier underestimated `6.9 m`!).
- **Measured straggler-inclusive batched generation throughput (`eval80_run1` no-tools, including prompt prefill and tail stragglers):** `Stock BF16 = 1,236 tok/s`, `Google W4 QAT = 1,665 tok/s`, `H3-QAT-4 = 1,912 tok/s` (vs optimistic steady-state `c=32` `1,613 / 2,420 / 2,798 tok/s`).
- **Two-stage `P=3072` abort + retry + prefix-cache overhead:** Charged at full `3,072` tokens on Stage 1a + `10%` Stage-1b prefix-cache re-prefill/scheduling overhead on continued items + full `2 × 3,676` tokens on aborted retries (`~33%` abort rate -> `~2.15` equivalent full attempts/item for live `P=3072`, on top of shared `K=3` = `3.0` attempts/item -> `~5.15` total live attempts/item/model, mean `~3,400` gen tok/attempt + `250` prefill tok).
- **Epistemic role of Phase 1 (`40` items):** **Primary purpose is an engineering feasibility & overhead study** (measuring real vLLM startup, prefix-cached Stage-1b continuation latency, live abort savings, and Arm 5a vs Arm 5b Baseten tool decomposition on real GPU time — NOT a powered proof of statistical superiority on `n=40`!).

| Phase & Workload | Fresh Non-Sealed Items | Attempts, Ablation & Live Runs per Model | Measured Cold Startups | Measured-Rate Compute (`c=32` straggler-inclusive + `c=1` probe) | Expected Total GPU Min | Expected HF Cost | Hard HF Cap | Expected / Cap Baseten |
|---|---:|---|---|---:|---:|---:|---:|---:|
| **Phase 1 — Live Engineering Feasibility Pilot** (Arm 5a controller-only vs Arm 5b + Baseten ablation included) | **`40` items** (`20` fresh computational math + `20` numerical/equation STEM) | Shared `K=3` (`120` rollouts/model) + dedicated live timed `P=3072` pass (`~86` equiv. attempts/model -> shared by Arms 5a & 5b!) + `6`-item `c=1` latency probe | `3.02 + 2.96 + 3.23 + 1.0 =` **`10.2 m`** | `BF16 9.5m` + `Google W4 7.0m` + `H3-QAT-4 6.1m` + `c=1 2.2m` = **`24.8 m`** | **`~35.0 min`** | **`$1.60`** | **`$2.10`** (`46m`) | **`$0.01`** (`~12` STEM disagreement calls) / **`$0.15`** cap |
| **Phase 1-Lite — Minimal 2-Model Feasibility Option** (`H3-QAT-4` vs `Stock BF16`, skipping Google W4 in pilot) | **`40` items** (`20` math + `20` STEM) | Same 6 arms incl. Arm 5a vs 5b ablation on 2 models | `3.02 + 3.23 + 1.0 =` **`7.3 m`** | `BF16 9.5m` + `H3-QAT-4 6.1m` + `c=1 1.5m` = **`17.1 m`** | **`~24.4 min`** | **`$1.12`** | **`$1.50`** (`33m`) | **`$0.01`** / **`$0.15`** cap |
| **Phase 2 — Conditional Powered Expansion** (ONLY if Phase 1 verifies live `P=3072` overhead `< 10%` & viable recovery) | **`120` items** (`60` math + `60` STEM) + `12 GiB` allocator-constrained pass | Shared `K=3` (`360` rollouts/model) + dedicated live `P=3072` pass + Arm 5a/5b ablation + `12 GiB` serving check | **`13.4 m`** (4 server starts) | `BF16 28.4m` + `Google W4 21.1m` + `H3-QAT-4 18.4m` + `12 GiB 4.0m` = **`71.9 m`** | **`~85.3 min`** (split across 2 jobs) | **`$3.91`** | **`$4.95`** (`108m`) | **`$0.03`** (`~35` STEM calls) / **`$0.25`** cap |

**Zero live EAC jobs are launched tonight (`$0.00` spent).** All live EAC execution remains strictly deferred until after Wednesday freeze, Thursday standalone sealed evaluation, and clean-checkout credential-free reproduction.

---

## 4. Historical Held-Out Gate Sensitivity (`shortest_natural_sft/dataset[test]`)

From `logs/eac/w3_eac_scientific_followup.json::historical_heldout_gate_sensitivity` (non-sealed `shortest_natural_sft/dataset[test]`, `137` rows):
- The sole flagged held-out row (`sft_test::train_math/35022/s0`, adjudicated by owner as `template_similarity`, `same_answer_or_isomorphic: "no"`, `0` optimizer exposure) comprises **`1,688 / 190,655 = 0.885%`** of held-out supervised tokens (`1,730` rendered tokens).
- Even under an extreme hypothetical `2.0 nat` NLL shift on that single item, mean held-out loss could shift by at most `0.01771` nats — well below G1 v4's `+0.0391` nat step-75 regression (`0.3859 -> 0.4250`), and Wave D's improvement (`0.4021 -> 0.3859`) was independently corroborated across `dev_math`, `MMLU-Pro`, `IFEval`, and `BFCL` with zero optimizer exposure to `sft_test`.
- **Caveat:** Neither the 5-level automated scan nor owner adjudication proves universal absence of contamination across upstream pretraining or deep semantic paraphrases; all original automated flags and reports remain preserved verbatim.
