# Post-Freeze Own-Model Intelligence Recovery & Generalization Specification

**Date:** 2026-12-09 (Post-Freeze — **Plan B Selected, CPU-Implemented & Dry-Run Verified**)  
**Frozen Standalone Flagship:** **`H3-QAT-4`** (`83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`, `5.914 GB` serialized, `5.97 GiB` loaded, B200-verified; full inherited lineage `Stock BF16 → conv_w4_23 [350 steps] → Wave C H3-Affine-4 [172 cal rows] → Wave D H3-QAT-4 [250 steps]` on Halo 1.3.0).  
**Status:** **Plan B SELECTED (`$0.00` spent across all providers in this phase).** Actual CPU-tested infrastructure implemented (`scripts/edgethink/edgethink_eval_suite.py`, `scripts/edgethink/edgethink_live_runner.py`, `scripts/edgethink/plan_b_bundles.py`). Zero GPU jobs, Baseten calls, sealed access, or public uploads launched prior to owner authorization.  
**Machine-Readable Spec & Freeze Manifest:** `configs/edgethink/post_freeze_recovery_spec.json`, `configs/edgethink/edgethink_eval_freeze.json`

---

## 1. Architectural Invariants & Advisor Safeguards (Non-Negotiable)

1. **Zero Test-Time Cloud LLM Escalation:** Every test-time generation, critique, retry, and selection pass runs **strictly on the evaluated model's own weights** (plus strictly deterministic `BasetenSandbox` verification in Level 2). Zero edge-to-cloud LLM critics or solver cascades.
2. **Zero Arbitrary Model Code in `BasetenSandbox`:** Per `halo/environments/sandbox/baseten.py:255-256` and `logs/wave_g/baseten_preflight.json`, `BasetenSandbox` has verified outbound HTTP egress (`network_isolated: false`). All sandbox verification runs exclusively through the expanded pure-stdlib fixed JSON dispatcher `_BASETEN_FIXED_RUNNER` in `scripts/edgethink/verified_solver.py` (9 allowlisted schema-validated tools: `arithmetic`, `unit_conversion`, `solve_equation`, `matrix_ops`, `statistics`, `verify_substitution`, `number_theory`, `combinatorics`, `poly_calculus`; zero `eval`/`exec`, strict AST/numeric/timeout bounds).
3. **Strict Verifier Blindness:** Inference-time deterministic verification receives **ONLY** information extracted from the user problem and model-generated candidates. Hidden gold answers, generator seeds, reference solutions, and evaluator metadata are strictly isolated from inference and live exclusively inside the post-hoc ground-truth grader.
4. **Standalone vs. System Separation:** Frozen `H3-QAT-4` single-shot metrics (including Thursday's sealed `MATH-500` + `AIME 2024–2026`) are reported strictly separately from `EdgeThink Core` and `EdgeThink Verified` test-time systems.
5. **Fair Baseline Treatment:** `Stock BF16`, `Google Official W4 QAT`, `H3-QAT-4`, and `Trained W4-4` receive equivalent access to adaptive routing, self-critique, and deterministic verification using **per-model calibration-fitted controller thresholds**. Every comparison reports both **same-strategy** and **matched-compute Pareto** curves (`Accuracy vs GPU-seconds / Dollars / VRAM`), charging 100% of generated tokens, aborted/discarded prefix tokens, repeated prefills, self-critique tokens, retries, tool calls, and cold startup overhead. Live timed runs are strictly separated from replayed CPU simulations.
6. **Explicit Claim Limitations:** 100% deterministic ground truth eliminates LLM-judge variance, **but does not eliminate programmatic generator/template design bias and does not independently establish broad conceptual or factual knowledge retention** (which remains evidenced separately by `MMLU-Pro`, `IFEval`, `BFCL`, and Item C predictive likelihood).

---

## 2. Two-Level Own-Model Recovery Architecture (`Fast`, `Balanced`, `Deep`)

All controller parameters, thresholds, and selector weights live in a lightweight CPU-side frozen JSON policy (strictly separate from the immutable `H3-QAT-4` weights).

| Mode | **Level 1 — `EdgeThink Core` (100% Own-Model)** | **Level 2 — `EdgeThink Verified` (`Core` + Selective `BasetenSandbox`)** | Ablation Contrast |
|---|---|---|---|
| **`Fast`** | Single-shot `K=1` (`seed=0`) + zero-cost deterministic structural validation; **1-retry structural repair** triggered ONLY on prompt-visible `IFEval` constraint misses or `BFCL` tool-schema/arg violations (`~10–15%` trigger rate). | Exact `Fast (Core)` + post-hoc blind deterministic check (`verify_substitution`, `number_theory`, `combinatorics`, `poly_calculus`, `unit_conversion`) when a checkable constraint is extracted from problem+candidate; **1 targeted repair retry** ONLY if deterministic check returns `satisfied: false`. | `Fast-Verified - Fast-Core` isolates pure single-shot deterministic verification lift. |
| **`Balanced`** | Calibrated CPU controller running two-stage prefix-cached **`P=3072` early abort / recoverability-aware `K=1 -> K=3`** routing + winning calibration selector (`majority`, `shortest-valid tie-break`, or `confidence/logprob-weighted`). Includes `Fast` IF/BFCL structural repair. | Runs on the **exact same live `Balanced (Core)` candidate pool** + invokes `_BASETEN_FIXED_RUNNER` strictly on checkable candidate disagreements (eliminates falsified candidates before fallback to `Balanced Core` selector). | `Balanced-Verified - Balanced-Core` isolates pure deterministic disagreement verification at zero extra GPU cost; `Balanced-Core - Fast-Core` isolates adaptive routing + selection. |
| **`Deep`** | Nested `K=5` (or calibrated `K=3/5`) own-model candidates + **disagreement-focused own-model self-critique** (triggered ONLY when top candidates disagree; fully charges critique prompt prefill + generation tokens). | Runs on the **exact same `Deep (Core)` candidate pool**, applying blind deterministic `BasetenSandbox` elimination BEFORE own-model self-critique (falling back to `Deep Core` on unverifiable items). | `Deep-Core - Balanced-Core` isolates deeper search + own-model self-critique; `Deep-Verified - Deep-Core` isolates deterministic pre-filtering before critique. |

### Generation vs. Selection Diagnostic Protocol (Calibration Only)
- On `Cal-72` (`24` math + `20` STEM = `44` reasoning items; `14` IF + `14` tool), nested **`K = 1 / 2 / 3 / 5`** pools per model quantify:
  1. **Generation ceiling:** `pass@1`, `pass@2`, `pass@3`, `pass@5`.
  2. **Selection headroom:** `pass@5 - best_CPU_selector` across shared candidates (`majority`, `shortest_valid`, `confidence_weighted`, `self_critique`).
  3. **Multi-Signal Diversity Stop Rule (`plan_b_bundles.evaluate_b1b_diversity_trigger`, replacing rigid `2 pp` trigger):** Evaluate **newly rescued item counts** (`K=1→3` and `K=3→5` over the `44` reasoning items), candidate diversity (`mean_distinct_answers_on_k1_wrong`), oracle-selection headroom (`pass@5 - best_selector`), Wilson 95% uncertainty intervals, and B1b cost (`$1.08` exp / `$1.50` cap). If selector headroom is already `>= 4` items, SKIP B1b (selection is the bottleneck). Permit **at most ONE** bounded alternative-method experiment (`B1b`) ONLY when generation diversity is demonstrably saturated (`newly_rescued_k3_to_k5 <= 1`, `mean_distinct_answers_on_k1_wrong < 1.75`, `k1_wrong >= 8`, and within budget).

---

## 3. 100% Deterministically Verifiable Fresh Evaluation Architecture

Zero sealed `reference/` seeding; zero LLM correctness-judge dependence; strict template/generator separation between Calibration and Final Generalization.

| Split | Total Items | Composition (100% Deterministic Ground Truth) | Separation & Freeze Contract |
|---|---:|---|---|
| **Fresh Calibration Set** | **`72` roots** | `24` math + `20` quantitative STEM + `14` deterministic IF + `14` deterministic tool-calling | Distinct programmatic generator families/templates from Final Suite; used exclusively to measure `pass@1/2/3/5`, run selector bake-off, calibrate per-model thresholds, and **freeze policy SHA-256 before touching Final Suite**. |
| **Untouched Final Generalization — Primary Roots** | **`240` roots** | `100` math (number theory, algebra/systems, combinatorics, poly calculus, recurrences) + `80` quantitative STEM (thermo, circuits, mechanics, kinetics, stoichiometry, unit physics) + `30` deterministic IF (exact structural/keyword/count/JSON checkers) + `30` deterministic tool-calling (exact schema/arg/irrelevance AST match) | Zero exposure during calibration; every generator seed, prompt hash, and deterministic verifier pinned & frozen before launch. |
| **Untouched Final Generalization — Paired Perturbations** | **`+60` variants** (`300` total final items) | Prespecified `30` math + `30` STEM parameter-perturbed / reworded pairs derived from the `240` roots | Tests true generalization & perturbation consistency via **family-clustered paired bootstrap 95% CIs (`10,000` resamples)**. |

- **Behavioral error audit feedback boundary:** Findings from the blinded Baseten 200-trajectory pilot inform **development-only controller design & calibration features**, NEVER Final Suite item selection or threshold tuning.

---

## 4. Provider-Specific Workload Costing (Measured `eval_80` Rates)

Anchored strictly to actual measured HF `RTX PRO 6000` (`$2.75/hr = $0.04583/min`) timings from `artifacts/verified_solver_23f/eval80_run1/report.json`:
- **Cold startup (download + `vllm serve` ready):** `Stock BF16 = 3.02 m`, `Google W4 QAT = 2.96 m`, `H3-QAT-4 = 3.23 m`, `W4-4 = ~3.10 m` (+ `1.0 m` container boot/job).
- **Straggler-inclusive batched throughput (incl. prefill & tail stragglers):** `Stock BF16 = 1,236 tok/s`, `Google W4 QAT = 1,665 tok/s`, `H3-QAT-4 = 1,912 tok/s`, `W4-4 = ~1,850 tok/s`.
- **Reserves Protected:** `$20` HF + `$30` Modal protected reserves untouched; `$16` HF + `$9` Modal final-val reserves reserved strictly for Thursday morning's mandatory sealed `MATH-500` + `AIME 2024–2026` evaluation (`$7.09` expected / `$11.92` cap).
- **Storage Impact:** Complete `300`-item × `4`-model × `K=5` raw JSONLs ≈ `~45 MB` raw (`~10 MB` gzipped) = `< 0.05 GB` (zero risk to `95.0 GB` HF private storage guard).

### Plan A — Free Competition Credits Only (`$3.31` Free HF Dev + `$8.78` Modal Dev Preserved + `$99+` Baseten)

| Stage (Strictly Post-Thursday Sealed Eval) | Scope & Models | GPU Min (`RTX PRO 6000`) | Expected HF | Hard HF Cap | Baseten SBX |
|---|---|---:|---:|---:|---:|
| **A0. Mandatory Clean-Clone Public Repro** | Fresh clone, `HF_TOKEN` unset (`H3-QAT-4` vs `BF16`) | `10 m` | `$0.45` | `$0.69` | `$0.00` |
| **A1. Fresh Calibration Pilot (`N=72`, nested `K=1/3`)** | `BF16`, `Google W4`, `H3-QAT-4` + live `P=3072` + Core/Verified ablation | `28.6 m` | `$1.31` | `$1.75` | `$0.02` |
| **A2. Standalone Fresh Generalization (`240` roots, `K=1`)** | `BF16`, `Google W4`, `H3-QAT-4` *(preserved even if A1 fails!)* | `29.9 m` | `$1.37` | `$1.75` | `$0.00` |
| **Plan A Total (Free Credits Only)** | **`$0.00` personal spent** *(optional `W4-4` / B200 overflow on `$8.78` Modal dev)* | **`68.5 m`** | **`$3.13`** | **`$4.19`*** | **`$0.02`** |

*\*Under strict `$3.31` free HF dev, Stage A2 hard cap is trimmed to remaining live settled balance (`~$1.55` cap -> `200` roots or `H3-QAT-4` + `BF16` + `Google W4` sequential with hard timeout). Plan A cannot fund `K=5`, `60` perturbations, `Deep` self-critique, or 3-mode Final Suite sweeps.*

### Plan B — Staged Research With Optional Personal Funding (Preferring HF `RTX PRO 6000` `$2.75/hr`)

*Do NOT spend personal funds automatically. Every stage below is gated behind explicit owner go/no-go after the prior stage settles.*

| Stage (Strictly Post-Thursday Sealed Eval) | Scope & Models | GPU Min (`RTX PRO 6000`) | Expected HF | Hard HF Cap | Baseten SBX | Funding Source |
|---|---|---:|---:|---:|---:|---|
| **B0. Mandatory Clean-Clone Public Repro** | Fresh clone, `HF_TOKEN` unset | `10.0 m` | `$0.45` | `$0.69` | `$0.00` | Free HF dev (`$3.31`) |
| **B1. Fresh Calibration (`N=72`, nested `K=1/2/3/5` + Live `P=3072` + Self-Critique)** | `BF16`, `Google W4`, `H3-QAT-4` (`~768k` tok/model) | `35.0 m` | `$1.60` | `$2.15` | `$0.05` | Free HF dev (leaves `~$1.26` free HF) |
| **B1b. Conditional Diversity Check** *(ONLY if `pass@5 - pass@3 < 2.0 pp`)* | Alternative-method prompting (`K=3`, `44` math+STEM, `3` models) | `23.5 m` | `$1.08` | `$1.50` | `$0.00` | Free HF dev / Personal |
| **B2. Standalone Final Generalization (`240` roots + `60` perturbations = `300`, `K=1`)** | **ALL 4 models** (`BF16`, `Google W4`, `H3-QAT-4`, `W4-4`) — *runs even if adaptive pilot fails* | `47.8 m` | `$2.19` | `$2.90` | `$0.00` | Personal HF top-up |
| **B3. Full 3-Mode Final Generalization (`300` items, `Fast`/`Balanced`/`Deep`, Core + Verified, reuses B2 `K=1`)** | `H3-QAT-4` (`$1.64`/`$2.30`), `Google W4` (`$1.84`/`$2.55`), `Stock BF16` (`$2.42`/`$3.25`) — 3 isolated jobs | `128.8 m` | `$5.90` | `$8.10` | `$0.25` | Personal HF top-up |
| **B4. Optional `W4-4` Adaptive + Live `12 GiB` Constrained-Memory Pareto Check** | `W4-4` adaptive (`$1.70`/`$2.35`) + live `12 GiB` `H3-QAT-4 Balanced-Verified` timing (`$0.83`/`$1.25`) | `55.0 m` | `$2.53` | `$3.60` | `$0.05` | Personal HF top-up |
| **Plan B Full Total (B0–B4)** | **All 4 models, 300 final items, 3 modes, Core+Verified, 12 GiB live Pareto** | **`~5.0 GPU-hr`** (`~3.5 h` wall parallelized) | **`$13.75`** | **`$18.94`** | **`$0.35`** | **`$3.31` free HF + `$10.44` exp (`$15.63` cap) personal** |

- **Selected Funding Envelope (Plan B):** Run **B0+B1** (`$2.84` combined cap) using existing **`$3.31` free HF dev credits** (`$0.47` headroom). After B1 calibration, owner is willing to contribute up to **`$18.00` personally to HF** (`$21.31` total HF dev vs `$18.94` aggregate Plan B cap; `$2.37` headroom). Keep the remaining **`$12.00` personal allowance**, **`$8.78` Modal dev**, and all **`$75.00` protected/final-validation reserves** (`$16` HF final-val, `$20` HF protected, `$9` Modal final-val, `$30` Modal protected) strictly restricted to their designated purposes.

---

## 5. Prespecified Advancement Gates, Failure Contingencies & Critical Path

### Stage Gates (`scripts/edgethink/plan_b_bundles.py`)
1. **B1 -> B1b Gate (Multi-Signal Diversity Trigger):** Replaces the rigid `2 pp` threshold with `evaluate_b1b_diversity_trigger` over the `44` reasoning calibration items (newly rescued counts, candidate diversity on K=1 failures, oracle-selector headroom, Wilson 95% CIs, and B1b `$1.08/$1.50` cost). Permits at most ONE bounded alternative-method experiment if generation diversity is saturated.
2. **B1 -> B3/B4 Advancement Gate (`evaluate_b1_advancement_gate`):** Advance from B1 to B3/B4 ONLY if ALL hold:
   - Live `P=3072` two-stage cancellation/continuation overhead is `<= 12%`, AND `0` sandbox security violations, AND verifier execution success `>= 90%`, AND
   - Positive adaptive or verifier signal (`core_net_rescued_items >= 2` OR `verified_net_rescued_over_core >= 1`) AND controller matches or beats `matched_random` allocation, AND
   - Per-model controller policies are SHA-256 frozen, owner authorizes B3/B4 after budget reconciliation, and Final-300 owner-isolated seed is revealed ONLY after policy freeze (zero tuning on final outcomes).
3. **Failure Contingency (Preserve B2 Regardless of B1):** If B1 fails the adaptive advancement gate, **STOP B3 and B4 immediately (saving `$8.43` expected / `$11.70` cap)** and STILL execute **Stage B2 (`$2.19` exp / `$2.90` cap)**, costing only the **minimum personal HF top-up needed for B2** (`max(0, $2.90 - remaining_free_hf_dev)`) instead of automatically spending `$18.00`.

### Thursday–Sunday Critical Path
- **Thu AM (Dec 10):** Mandatory owner-operated 3-seed sealed `MATH-500` + `AIME 2024–2026` (`$16` HF final-val reserve) -> Public HF model/dataset publish -> Stage B0 clean-clone `reproduce_eval.py` (`HF_TOKEN` unset).
- **Thu PM (Dec 10):** Stage B1 fresh calibration (`~35m`, free HF dev) + gate review -> optional B1b (`~24m`) -> freeze controller policy SHA-256.
- **Fri AM–PM (Dec 11):** Stage B2 standalone fresh generalization (`~48m`) + conditional Stage B3 (3 parallel RTX PRO 6000 jobs, `~55m` wall-clock) + conditional Stage B4 (`~55m`). **Hard cutoff for ALL GPU jobs: Friday Dec 11 evening EST.**
- **Sat–Sun AM (Dec 12–13):** Lovable public writeup, walkthrough video, official Docker `trufflehog` trajectory verification, final `competition/submission.yaml` (`final_review: true`), X post, and public fork push by **Sunday noon EST** (well ahead of Dec 13, 11:59 PM PT).
