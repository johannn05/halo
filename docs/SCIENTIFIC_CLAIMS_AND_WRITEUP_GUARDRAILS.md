# Scientific Claims & Writeup Guardrails (Corrected Pre-Freeze Standard)

**Date:** 2026-12-09  
**Purpose:** Single authoritative boundary between **defensible empirical claims** and **prohibited overclaims** for the EdgeThink research writeup, HF cards, and submission summary.

---

## 1. Where Should the Bits Go? (Precision Allocation & Native Deployment)

| Defensible Claim | Prohibited Overclaim |
|---|---|
| `H3-QAT-4` compresses `google/gemma-4-E4B-it` (`15.99 GB` BF16) to **`5.91 GB` (`5.51 GiB`)** serialized / **`5.97 GiB`** loaded VRAM (`-9.39 GiB` vs BF16, `-5.11 GiB` vs Google Official W4 QAT `11.08 GiB`) using unmodified Halo 1.3.0 / vLLM 0.32.0 (`HummingLinearKernel` INT3 `g=32` on 84 gate/up linears, `MarlinLinearKernel` INT4 `g=64` on 174 attn/down linears, INT4 `g=128` PLE). | Do NOT claim physical 8 GB or 12 GB consumer GPU deployment is verified: our constrained-memory tests used **vLLM allocator caps on an RTX PRO 6000** (allocator proxy, not physical consumer hardware). |
| Under matched allocator-constrained serving (`12 GiB` / `8 GiB` nominal ceilings), `H3-QAT-4` starts cleanly with substantial KV capacity where `Stock BF16` and `Google Official W4 QAT` fail or have severely reduced KV headroom, while achieving `1.74x`–`1.82x` BF16 batched throughput. | Do NOT omit transient startup/profiling VRAM peaks or claim zero-overhead 8 GB consumer fit. |
| Under matched 3-seed Frozen 710 evaluation, `H3-QAT-4` achieves `56.44%` strict / `56.67%` relaxed `dev_math` (`+2.22 pp [-1.78, +6.22]` strict [`p_holm = 1.0`] and `+4.03 pp` `MMLU-Pro` vs PTQ `H3-Affine-4`; `+16.89 pp` strict [`p_holm = 0.0024`] vs `Google Official W4 QAT` [`39.56%` strict / `58.89%` relaxed]) and preserves tool-calling schema integrity on real `BasetenSandbox` tasks where Google Official W4 QAT showed a `48.9%` schema collapse on `eval_80`. | Do NOT claim `+10.0 pp` over `H3-Affine-4` (actual 3-seed Frozen 710 delta is `+2.22 pp` strict / `+2.00 pp` relaxed). Do NOT treat non-significant differences vs `Stock BF16` as proof of statistical equivalence; distinguish inference-seed replication from independent training-seed replication. |

---

## 2. What Intelligence Survives Compression? (`G0 vs G1` & Predictive Compression)

| Defensible Claim | Prohibited Overclaim |
|---|---|
| **`G0 v5` vs `G1 v4` (corrected causal scope):** Under the shared 75-step hybrid-QAT continuation recipe, the **tested earlier student-lineage continuation recipe (`G0 v5`)** strongly outperformed the **tested external curated recipe (`G1 v4`)** (`+12.00 pp` strict `dev_math` [`p=0.0079`], `+4.17 pp` `MMLU-Pro`, `-0.0408` nats held-out loss). | Do NOT call `G0 v5` "strictly current-checkpoint on-policy supervision" (it uses earlier student-lineage `shortest_natural_sft` traces). Do NOT claim `G0 vs G1` definitively isolates single-factor supervision-distribution shock (disclose post-hoc execution decision, domain composition difference, `v5` replay shift, and `+4.263%` actual first-half token mismatch). |
| **Predictive compression (P0.2 & Item C):** Across 6–7 checkpoints, raw-prose `bpb` and full-solution/equation conditional `bpt` are **heavily confounded by exposition style** (`+0.52` to `+0.72 bpt` shift from rewriting identical proofs into numbered steps; failed `G1 v4` achieves the lowest full-solution `bpt` despite `-14 pp` behavioral collapse). Conditioned `final_answer_tokens` `bpt` aligns directionally with behavioral competence, **subject to direct packed-kernel numerical-precision verification** (labeled exploratory if unresolved). | Do NOT equate teacher-forced likelihood or idealized predictive-coding length `L_total = 8S + D·r` with autonomous multi-step reasoning competence, actual entropy-coded file size, causal proof, or a universal measure of intelligence. |

---

## 3. Where Should the Computation Go? (EAC & Selective Baseten Verification)

| Defensible Claim | Prohibited Overclaim |
|---|---|
| **Offline EAC gate scorecard (`dev_math`, `OFFLINE_SIMULATION`):** **No single operating point simultaneously clears all three advancement gates** without pooling across policies. `early_abort_P3072 (eta=0.05)` comes closest (`60.67%` relaxed [`+4.00 pp`], `+1.65 pp [-0.14, +3.66]` vs matched random, `2.268s` `c=32` / `29.43s` `c=1` vs BF16 `2.152s` / `29.34s`). | Do NOT pool favorable gates from different operating points or present offline GPU-second simulations as live measured wall-clock latency. |
| **Brevity-selection decomposition:** Roughly **two-thirds** of `H3-QAT-4`'s headline `+20.00 pp` shortest-of-3 lift comes from avoiding truncated/runaway derivations (complete non-truncated discordant subset drops to `+6.41 pp [-14.1, +25.6]`, `-539 tok`), while simultaneous fixed-effects conditional logit confirms a statistically significant residual negative `log_tokens` slope strictly on the 3 INT4-PLE `shortest_natural_sft` models and on `0/3` non-SFT baselines (`Stock BF16`, `Google W4 QAT`, `Stock W4 PTQ-8`) and `H3-QAT-8`. | Do NOT attribute `+20 pp` purely to intrinsic conciseness independent of truncation, nor claim it holds uniformly across all quantized or SFT models. |
| **Live EdgeThink Core/Verified Evaluation & Metric Separation:** Standalone single-shot checkpoint metrics (`ft-gemma`, including Thursday's sealed `MATH-500` + `AIME 2024–2026`) remain strictly separate from post-freeze `EdgeThink Core` (own-model controller) and `EdgeThink Verified` (Core + selective deterministic `BasetenSandbox`) system metrics. Pre-freeze weight training is closed (`H3-QAT-4` frozen; `G0 v5` and `G1 v4` archived as experimental controls); per-model controller thresholds are calibrated on fresh `Cal-72` before touching isolated `Final-300`. | Do NOT report multi-attempt `EdgeThink Core/Verified` scores as standalone `ft-gemma` checkpoint scores, do NOT confuse replayed CPU estimates with live vLLM measurements, and do NOT launch paid post-freeze GPU runs before Thursday's mandatory standalone sealed evaluation and public reproduction. |

---

## 4. Historical Contamination Audit & Held-Out Gate Robustness

| Defensible Claim | Prohibited Overclaim |
|---|---|
| All 25 owner-operated 5-level scans (`h3_sft_train`, `h3_cal_test`, `g1_v4`, `g0_v4`, `g0_v5`) found `0` exact/normalized/fuzzy-13gram/structural overlaps and `3` automated `near_duplicate` flags (`2` unique pairs), all manually owner-adjudicated as `template_similarity` (`same_answer_or_isomorphic: "no"`, `0` genuine duplicates, `0` unresolved). | Do NOT claim the audit proves universal absence of contamination across upstream pretraining or deep semantic paraphrases; preserve all original automated flags and reports verbatim. |
| Using explicit per-example packed NLLs (`logs/historical_audit/heldout_gate_bounds_verified.json`) and cross-entropy non-negativity (`NLL >= 0`), row `4` (`train_math/35022/s0`, `0` optimizer/calibration exposure, `0.1535` nats at step 0, `0.1486` nats at step 250) **mathematically cannot flip** Wave D's step-125 continuation gate (`max possible drop = 0.001708 < 0.002234` HF batch-2) or `G0 v5`'s step-75 gate (`0.001654 < 0.001733`), and accounts for only `1.8%` (`+0.000715 / 0.039058`) of `G1 v4`'s step-75 stop margin. | Explicitly disclose that per-row losses come from packed PLE-INT4 `p02_run3` rather than in-run BF16-PLE per-row logs (which were not saved individually). |
