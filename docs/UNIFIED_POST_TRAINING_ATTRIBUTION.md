# EdgeThink — Unified 6-Stage Post-Training Attribution & Option C Provenance

> **Generated:** `2026-12-11T10:24:36Z` (CPU-only, `$0.00` spent; schema `edgethink.unified_six_stage_attribution.v1`; `gold_or_prompts_exposed: false`).  
> **Research Closure:** Option C is accepted; all further LoRA, GRPO, and weight-training research is **closed** for this competition. **`H3-QAT-4`** (`83f8829e...`) remains the immutable competition flagship; `final_review: false`.

## Epistemic & Statistical Guardrails

- Stage 2 (conv_w4_bf16_master) is the continuous BF16 master of Stage-1 W4 fake-quantized QAT-SFT evaluated without deployment quantization; it is NOT a conventional unquantized BF16 SFT control.
- Single-seed Frozen-710 contrasts (n=240 MMLU, n=56 STEM, n=184 Non-STEM, n=150 dev_math, n=160 IFEval/BFCL) do NOT establish equivalence when p >= 0.05; non-significance reflects limited statistical power, not proof of null effect.
- Strict-versus-relaxed dev_math ratios are DESCRIPTIVE scoring accounting decompositions on identical completions, NOT causal proof that boxing formatting alone explains an exact percentage of capability improvement; always report strict and relaxed side by side.
- Nominal (raw p < 0.05) findings that fail Holm-Bonferroni multiplicity correction (p_holm >= 0.05) MUST be described as nominal/exploratory evidence rather than multiplicity-confirmed statistical discoveries.
- Single-seed Stage-2 challenger metrics are NEVER directly contrasted against 3-seed baseline means; the 3-seed Frozen-710 table is strictly segregated as secondary reference context.
- Stage 6 test-time verification and adaptive compute results come from separate multi-candidate protocols and benchmarks and are NOT additive onto single-shot Frozen-710 accuracy.

---

## 1. Unified Stages 1–5 Attribution Table (Matched Single-Seed Frozen-710, Seed 0)

All rows below evaluate the exact frozen 710-prompt Seed-0 request queue (`138ca5da...`, identical prompts, ordering, and per-item seeds, `max_new_tokens=8192`, `T=1.0`, `top_p=0.95`, `top_k=64`). Untrained PTQ and external QAT comparators are explicitly labeled as reference rows.

| Stage | Model / Checkpoint | Disk / Loaded GiB | Decoder bpw / PLE | MMLU-Pro (`n=240`) | MMLU STEM (`n=56`) | MMLU Non-STEM (`n=184`) | `dev_math` Strict (`n=150`) | `dev_math` Relaxed | `dev_math` Boxed / Trunc | IFEval (`n=160`) | BFCL (`n=160`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stage 1** | Stock BF16 | `14.89` / `15.20-15.36` | `16.00` / BF16 | `67.50%` (162) | `73.21%` (41) | `65.76%` (121) | `46.67%` (70) | `56.67%` (85) | `75.33%` / `6.67%` | `80.00%` (128) | `83.75%` (134) |
| **Ref (Untrained PTQ)** | Untrained Stock W4-8 | `6.99` / `7.49` | `4.25` / INT8 | `64.58%` (155) | `64.29%` (36) | `64.67%` (119) | `42.67%` (64) | `55.33%` (83) | `74.67%` / `4.00%` | `78.12%` (125) | `87.50%` (140) |
| **Ref (Untrained PTQ)** | Untrained Stock W4-4 | `5.68` / `6.18` | `4.25` / INT4 | `66.25%` (159) | `66.07%` (37) | `66.30%` (122) | `42.00%` (63) | `58.00%` (87) | `73.33%` / `3.33%` | `82.50%` (132) | `89.38%` (143) |
| **Stage 2** | Stage-1 W4 QAT-SFT Continuous Master (unquantized eval) | `14.89` / `15.20` | `16.00` / BF16 | `66.67%` (160) | `69.64%` (39) | `65.76%` (121) | `58.67%` (88) | `58.67%` (88) | `88.67%` / `12.00%` | `85.62%` (137) | `87.50%` (140) |
| **Stage 3a** | Trained W4-8 (W4 decoder + INT8 PLE) | `6.99` / `7.49` | `4.25` / INT8 | `67.50%` (162) | `64.29%` (36) | `68.48%` (126) | `56.00%` (84) | `56.67%` (85) | `88.67%` / `9.33%` | `81.25%` (130) | `88.75%` (142) |
| **Stage 3b** | Trained W4-4 (W4 decoder + INT4 PLE) | `5.68` / `6.18` | `4.25` / INT4 | `64.17%` (154) | `67.86%` (38) | `63.04%` (116) | `54.67%` (82) | `54.67%` (82) | `86.00%` / `14.67%` | `83.75%` (134) | `90.00%` (144) |
| **Stage 4** | H3-Affine-4 (pre-Wave-D recovery) | `5.51` / `5.62-5.73` | `3.88` / INT4 | `58.75%` (141) | `60.71%` (34) | `58.15%` (107) | `50.00%` (75) | `50.67%` (76) | `86.67%` / `12.67%` | `78.75%` (126) | `88.12%` (141) |
| **Stage 5** | H3-QAT-4 (post-Wave-D flagship, immutable) | `5.51` / `5.62-5.73` | `3.88` / INT4 | `62.50%` (150) | `62.50%` (35) | `62.50%` (115) | `56.67%` (85) | `57.33%` (86) | `90.67%` / `8.00%` | `81.88%` (131) | `88.75%` (142) |
| **Ref (External QAT)** | Google Official W4 QAT | `10.72` / `11.08` | `4.25` / BF16 (uncompressed) | `65.42%` (157) | `69.64%` (39) | `64.13%` (118) | `38.00%` (57) | `58.67%` (88) | `62.00%` / `8.67%` | `81.25%` (130) | `82.50%` (132) |

---

## 2. Descriptive Capability-Loss & Wave-D Recovery Fractions (Seed 0 Point Estimates)

> **Caveat:** Ratios below are **descriptive Seed-0 point-estimate fractions** (`n=240` MMLU, `n=56` STEM, `n=184` Non-STEM, `n=150` `dev_math`, `n=160` IFEval/BFCL). They do **not** represent causal isolation of SFT vs QAT vs PLE compression and carry sampling uncertainty reflected in Section 3's paired confidence intervals.

| Metric (`n`) | S1→S2 Master Δ | S2→S3a W4+INT8 Δ | S3a→S3b PLE INT4 Δ | S3b→S4 H3 W3 Δ | S2→S4 Total Deploy Quant Δ | S1→S4 Total Pre-Recov Δ | Master Share of S1→S4 Drop | Deploy-Quant Share of S1→S4 Drop | S4→S5 Wave-D Recovery Δ | Wave-D Recovery of S2→S4 Drop | Wave-D Recovery of S1→S4 Drop | Net S1→S5 Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MMLU-Pro overall (240) | `-0.83 pp` | `+0.83 pp` | `-3.33 pp` | `-5.42 pp` | `-7.92 pp` | `-8.75 pp` | `9.5%` | `90.5%` | `+3.75 pp` | `47.4%` | `42.9%` | `-5.00 pp` |
| MMLU-Pro Non-STEM (184) | `+0.00 pp` | `+2.72 pp` | `-5.43 pp` | `-4.89 pp` | `-7.61 pp` | `-7.61 pp` | `0.0%` | `100.0%` | `+4.35 pp` | `57.1%` | `57.1%` | `-3.26 pp` |
| MMLU-Pro STEM (56) | `-3.57 pp` | `-5.36 pp` | `+3.57 pp` | `-7.14 pp` | `-8.93 pp` | `-12.50 pp` | `28.6%` | `71.4%` | `+1.79 pp` | `20.0%` | `14.3%` | `-10.71 pp` |
| `dev_math` strict (150) | `+12.00 pp` | `-2.67 pp` | `-1.33 pp` | `-4.67 pp` | `-8.67 pp` | `+3.33 pp` | `n/a` | `n/a` | `+6.67 pp` | `76.9%` | `n/a` | `+10.00 pp` |
| `dev_math` relaxed (150) | `+2.00 pp` | `-2.00 pp` | `-2.00 pp` | `-4.00 pp` | `-8.00 pp` | `-6.00 pp` | `n/a` | `n/a` | `+6.67 pp` | `83.3%` | `111.1%` | `+0.67 pp` |
| IFEval (160) | `+5.62 pp` | `-4.38 pp` | `+2.50 pp` | `-5.00 pp` | `-6.88 pp` | `-1.25 pp` | `n/a` | `n/a` | `+3.12 pp` | `45.5%` | `250.0%` | `+1.88 pp` |
| BFCL (160) | `+3.75 pp` | `+1.25 pp` | `+1.25 pp` | `-1.88 pp` | `+0.62 pp` | `+4.38 pp` | `n/a` | `n/a` | `+0.62 pp` | `n/a` | `n/a` | `+5.00 pp` |

**Key Descriptive Attribution Takeaways (Seed 0):**
- **MMLU-Pro overall (`n=240`):** Of the `-8.75 pp` (`-21` items) Stock BF16 → `H3-Affine-4` pre-recovery drop, only `-0.83 pp` (`-2/21 = 9.5%`) appears in Stage-1's continuous master (`acb4226f...`), whereas `-7.92 pp` (`-19/21 = 90.5%`, exact McNemar `p=0.0226`, Holm Family B `p=0.1354`) occurs across deployment quantization (`Trained W4-8` `+0.83 pp` → `PLE INT4` `-3.33 pp` → `H3 W3-affine` `-5.42 pp`). Wave-D (`H3-QAT-4`) restores `+3.75 pp` (`+9` items = **`47.4%`** of the post-master quantization drop; **`42.9%`** of the total Stock BF16 drop), leaving a net `-5.00 pp` (`-12` items) Seed-0 deficit (`16.7%` present in master, `83.3%` post-master).
- **MMLU-Pro Non-STEM (`n=184`) vs. Quantitative STEM (`n=56`):** Non-STEM shows **`0.00 pp` (`0.0%`)** change in the continuous master (`121/184 -> 121/184`), `-7.61 pp` (`-14` items, `100.0%` of drop) under deployment quantization, and `+4.35 pp` (`+8/14 = 57.1%`) recovery under Wave-D. Quantitative STEM shows `-3.57 pp` (`-2/7 = 28.6%`) in the continuous master, `-8.93 pp` (`-5/7 = 71.4%`) under deployment quantization, and only `+1.79 pp` (`+1/5 = 20.0%`) recovery under Wave-D — but with `n=56`, every STEM contrast has wide CIs (`~±10–14 pp`) and remains exploratory.
- **Descriptive Strict vs. Relaxed `dev_math` Scoring Decomposition (`n=150`, descriptive accounting only — NOT causal proof that boxing formatting alone explains an exact percentage of improvement):**
  - **Stage 2 - Stage 1:** Strict `+12.00 pp`, Relaxed `+2.00 pp`, Descriptive Strict−Relaxed delta `+10.00 pp` (descriptive strict-vs-relaxed gap-closure ratio `83.3%`), `boxed_valid` `+13.33 pp`.
  - **Matched W4+INT8 (Trained W4-8 - Stock W4-8):** Strict `+13.33 pp`, Relaxed `+1.33 pp`, Descriptive Strict−Relaxed delta `+12.00 pp` (descriptive strict-vs-relaxed gap-closure ratio `90.0%`), `boxed_valid` `+14.00 pp`.
  - **Matched W4+INT4 (Trained W4-4 - Stock W4-4):** Strict `+12.67 pp`, Relaxed `-3.33 pp`, Descriptive Strict−Relaxed delta `+16.00 pp` (descriptive strict-vs-relaxed gap-closure ratio `126.3%`), `boxed_valid` `+12.67 pp`.
  - **Stage 4 - Stage 2:** Strict `-8.67 pp`, Relaxed `-8.00 pp`, Descriptive Strict−Relaxed delta `-0.67 pp`, `boxed_valid` `-2.00 pp`.
  - **Stage 5 - Stage 4:** Strict `+6.67 pp`, Relaxed `+6.67 pp`, Descriptive Strict−Relaxed delta `+0.00 pp` (descriptive strict-vs-relaxed gap-closure ratio `0.0%`), `boxed_valid` `+4.00 pp`.
  - **Stage 5 - Stage 1:** Strict `+10.00 pp`, Relaxed `+0.67 pp`, Descriptive Strict−Relaxed delta `+9.33 pp` (descriptive strict-vs-relaxed gap-closure ratio `93.3%`), `boxed_valid` `+15.33 pp`.
  - **Stage 5 - Google W4 QAT:** Strict `+18.67 pp`, Relaxed `-1.33 pp`, Descriptive Strict−Relaxed delta `+20.00 pp` (descriptive strict-vs-relaxed gap-closure ratio `107.1%`), `boxed_valid` `+28.67 pp`.

  Descriptively, comparing strict boxed grading against relaxed grading on identical Seed-0 completions shows that Stage 1's `+12.00 pp` strict `dev_math` lift over Stock BF16 coincides with a `+10.00 pp` closure of the strict-minus-relaxed gap (descriptive ratio `83.3%`, alongside a `+2.00 pp` relaxed delta, `p=0.6636`) — consistent with substantial formatting recovery rather than pure underlying math reasoning gains, though this scoring decomposition is **descriptive accounting, not causal proof** of an exact formatting percentage. By contrast, the `H3-Affine-4` quantization drop (`-8.67 pp` strict / `-8.00 pp` relaxed) and Wave-D recovery (`+6.67 pp` strict / `+6.67 pp` relaxed = descriptive `83.3%` recovery of relaxed math drop, `0.00 pp` strict-minus-relaxed shift) move strict and relaxed scores together. End-to-end (`Stock BF16 → H3-QAT-4`, Seed 0), strict rises `+10.00 pp` while relaxed is `+0.67 pp` (`p=1.0000`, descriptive gap-closure ratio `93.3%`; 3-seed relaxed is `-3.33 pp`).

---

## 3. Paired Bootstrap 95% CIs, Exact McNemar Tests & Multiplicity Adjustments (Seed 0)

All CIs use 10,000 paired problem-level bootstrap resamples (`seed=20261205`). Exact two-sided binomial McNemar `p` is computed on discordant item pairs `(wins/losses)`. Three prespecified Holm-Bonferroni multiplicity families are reported:
- **Family A (`m=20`):** 5 sequential stage transitions × 4 core suites (`MMLU overall`, `dev_math strict`, `IFEval`, `BFCL`).
- **Family B (`m=6` per MMLU slice):** 6 key MMLU-Pro attribution contrasts (`S2-S1`, `S3b-S2`, `S4-S2`, `S5-S4`, `S5-S2`, `S5-S1`).
- **Family C (`m=8`):** 2 matched-quantization contrasts (`Trained W4-8 - Untrained Stock W4-8` and `Trained W4-4 - Untrained Stock W4-4`) × 4 core suites.
- **Multiplicity & Power Caveat:** Single-seed Frozen-710 contrasts are underpowered for `3–6 pp` effects and exclude training-seed variation. A non-significant raw or Holm-adjusted `p >= 0.05` **never** proves equivalence between stages.

### 3.1 MMLU-Pro Attribution Contrasts (Overall `n=240`, STEM `n=56`, Non-STEM `n=184`)

| Contrast | Overall Δ pp [95% CI] (`W/L`, raw `p`, Holm `p`) | STEM Δ pp [95% CI] (`W/L`, raw `p`, Holm `p`) | Non-STEM Δ pp [95% CI] (`W/L`, raw `p`, Holm `p`) |
|---|---|---|---|
| Stage 2 - Stage 1 (Stage-1 QAT-SFT continuous master vs Stock BF16) | `-0.83` `[-5.83, +4.17]` (`18/20`, `p=0.8714`, `p_H=0.9769`) | `-3.57` `[-14.29, +5.36]` (`3/5`, `p=0.7266`, `p_H=1.0000`) | `+0.00` `[-5.98, +5.98]` (`15/15`, `p=1.0000`, `p_H=1.0000`) |
| Stage 3a - Stage 2 (W4 decoder + INT8 PLE deployment from master) | `+0.83` `[-4.58, +6.25]` (`23/21`, `p=0.8804`, `p_H=—`) | `-5.36` `[-16.07, +7.14]` (`4/7`, `p=0.5488`, `p_H=—`) | `+2.72` `[-3.26, +8.70]` (`19/14`, `p=0.4869`, `p_H=—`) |
| Stage 3b - Stage 3a (PLE INT8 -> INT4 under W4 decoder) | `-3.33` `[-8.75, +2.08]` (`19/27`, `p=0.3020`, `p_H=—`) | `+3.57` `[-8.93, +16.07]` (`8/6`, `p=0.7905`, `p_H=—`) | `-5.43` `[-11.41, +0.54]` (`11/21`, `p=0.1102`, `p_H=—`) |
| Stage 4 - Stage 3b (W4 -> H3 mixed W3-affine/W4 before Wave-D) | `-5.42` `[-11.67, +0.83]` (`21/34`, `p=0.1048`, `p_H=—`) | `-7.14` `[-19.64, +5.36]` (`4/8`, `p=0.3877`, `p_H=—`) | `-4.89` `[-11.96, +2.17]` (`17/26`, `p=0.2221`, `p_H=—`) |
| Stage 5 - Stage 4 (Wave-D H3-QAT recovery) | `+3.75` `[-2.08, +9.17]` (`29/20`, `p=0.2529`, `p_H=0.8106`) | `+1.79` `[-10.71, +14.29]` (`7/6`, `p=1.0000`, `p_H=1.0000`) | `+4.35` `[-2.17, +10.87]` (`22/14`, `p=0.2430`, `p_H=1.0000`) |
| Stage 3b - Stage 2 (W4 + INT4 PLE deployment from master) | `-2.50` `[-8.33, +3.33]` (`23/29`, `p=0.4885`, `p_H=0.9769`) | `-1.79` `[-14.29, +10.71]` (`6/7`, `p=1.0000`, `p_H=1.0000`) | `-2.72` `[-9.24, +3.80]` (`17/22`, `p=0.5224`, `p_H=1.0000`) |
| Stage 4 - Stage 2 (Total pre-Wave-D deployment quant from master) | `-7.92` `[-14.58, -1.67]` (`22/41`, `p=0.0226`, `p_H=0.1354`) | `-8.93` `[-23.21, +5.36]` (`7/12`, `p=0.3593`, `p_H=1.0000`) | `-7.61` `[-14.67, -0.54]` (`15/29`, `p=0.0488`, `p_H=0.2926`) |
| Stage 5 - Stage 2 (Net post-master delta remaining after Wave-D) | `-4.17` `[-10.00, +1.25]` (`20/30`, `p=0.2026`, `p_H=0.8106`) | `-7.14` `[-21.43, +7.14]` (`6/10`, `p=0.4545`, `p_H=1.0000`) | `-3.26` `[-9.24, +2.72]` (`14/20`, `p=0.3915`, `p_H=1.0000`) |
| Stage 5 - Stage 1 (End-to-end Stock BF16 -> H3-QAT-4, Seed 0) | `-5.00` `[-10.83, +0.83]` (`19/31`, `p=0.1189`, `p_H=0.5946`) | `-10.71` `[-23.21, +1.79]` (`4/10`, `p=0.1796`, `p_H=1.0000`) | `-3.26` `[-9.78, +3.26]` (`15/21`, `p=0.4050`, `p_H=1.0000`) |
| Stage 5 - Stage 3b (H3-QAT-4 vs Trained W4-4 at matched INT4 PLE) | `-1.67` `[-7.92, +4.17]` (`25/29`, `p=0.6835`, `p_H=—`) | `-5.36` `[-17.86, +5.36]` (`4/7`, `p=0.5488`, `p_H=—`) | `-0.54` `[-7.61, +6.52]` (`21/22`, `p=1.0000`, `p_H=—`) |
| Matched W4+INT8: Trained W4-8 - Untrained Stock W4-8 | `+2.92` `[-2.50, +8.33]` (`25/18`, `p=0.3604`, `p_H=1.0000`) | `+0.00` `[-10.71, +10.71]` (`5/5`, `p=1.0000`, `p_H=—`) | `+3.80` `[-2.17, +9.78]` (`20/13`, `p=0.2962`, `p_H=—`) |
| Matched W4+INT4: Trained W4-4 - Untrained Stock W4-4 | `-2.08` `[-7.08, +3.33]` (`18/23`, `p=0.5327`, `p_H=1.0000`) | `+1.79` `[-8.93, +12.50]` (`5/4`, `p=1.0000`, `p_H=—`) | `-3.26` `[-9.24, +2.72]` (`13/19`, `p=0.3771`, `p_H=—`) |
| Ref: Untrained Stock W4-8 - Stock BF16 | `-2.92` `[-7.92, +2.08]` (`16/23`, `p=0.3368`, `p_H=—`) | `-8.93` `[-19.64, +0.00]` (`2/7`, `p=0.1797`, `p_H=—`) | `-1.09` `[-7.07, +4.89]` (`14/16`, `p=0.8555`, `p_H=—`) |
| Ref: Untrained Stock W4-4 - Stock BF16 | `-1.25` `[-6.25, +3.75]` (`17/20`, `p=0.7428`, `p_H=—`) | `-7.14` `[-17.86, +3.57]` (`3/7`, `p=0.3438`, `p_H=—`) | `+0.54` `[-4.89, +5.98]` (`14/13`, `p=1.0000`, `p_H=—`) |
| Ref: Trained W4-4 - Stock BF16 | `-3.33` `[-8.75, +2.08]` (`18/26`, `p=0.2912`, `p_H=—`) | `-5.36` `[-16.07, +5.36]` (`4/7`, `p=0.5488`, `p_H=—`) | `-2.72` `[-8.70, +3.26]` (`14/19`, `p=0.4869`, `p_H=—`) |
| Ref: H3-QAT-4 - Google Official W4 QAT (Seed 0) | `-2.92` `[-8.75, +2.92]` (`21/28`, `p=0.3916`, `p_H=—`) | `-7.14` `[-17.86, +3.57]` (`3/7`, `p=0.3438`, `p_H=—`) | `-1.63` `[-8.15, +4.89]` (`18/21`, `p=0.7493`, `p_H=—`) |

### 3.2 `dev_math` (Strict & Relaxed, `n=150`), IFEval (`n=160`), and BFCL (`n=160`) Contrasts

| Contrast | `dev_math` Strict Δ pp [95% CI] (`W/L`, raw `p`, Holm `p`) | `dev_math` Relaxed Δ pp [95% CI] (`W/L`, raw `p`) | IFEval Δ pp [95% CI] (`W/L`, raw `p`, Holm `p`) | BFCL Δ pp [95% CI] (`W/L`, raw `p`, Holm `p`) |
|---|---|---|---|---|
| Stage 2 - Stage 1 (Stage-1 QAT-SFT continuous master vs Stock BF16) | `+12.00` `[+4.67, +19.33]` (`26/8`, `p=0.0029`, `p_H=0.0587`) | `+2.00` `[-4.00, +8.00]` (`12/9`, `p=0.6636`) | `+5.62` `[+0.62, +11.25]` (`14/5`, `p=0.0636`, `p_H=1.0000`) | `+3.75` `[-0.62, +8.12]` (`10/4`, `p=0.1796`, `p_H=1.0000`) |
| Stage 3a - Stage 2 (W4 decoder + INT8 PLE deployment from master) | `-2.67` `[-9.33, +4.00]` (`11/15`, `p=0.5572`, `p_H=1.0000`) | `-2.00` `[-8.67, +4.67]` (`11/14`, `p=0.6900`) | `-4.38` `[-10.00, +1.25]` (`6/13`, `p=0.1671`, `p_H=1.0000`) | `+1.25` `[-2.50, +5.00]` (`6/4`, `p=0.7539`, `p_H=1.0000`) |
| Stage 3b - Stage 3a (PLE INT8 -> INT4 under W4 decoder) | `-1.33` `[-7.33, +4.67]` (`9/11`, `p=0.8238`, `p_H=1.0000`) | `-2.00` `[-8.00, +4.00]` (`9/12`, `p=0.6636`) | `+2.50` `[-1.88, +6.88]` (`9/5`, `p=0.4239`, `p_H=1.0000`) | `+1.25` `[-1.88, +4.38]` (`4/2`, `p=0.6875`, `p_H=1.0000`) |
| Stage 4 - Stage 3b (W4 -> H3 mixed W3-affine/W4 before Wave-D) | `-4.67` `[-12.00, +2.67]` (`12/19`, `p=0.2810`, `p_H=1.0000`) | `-4.00` `[-11.33, +2.67]` (`12/18`, `p=0.3616`) | `-5.00` `[-11.25, +0.62]` (`8/16`, `p=0.1516`, `p_H=1.0000`) | `-1.88` `[-4.38, +0.62]` (`1/4`, `p=0.3750`, `p_H=1.0000`) |
| Stage 5 - Stage 4 (Wave-D H3-QAT recovery) | `+6.67` `[+0.00, +13.33]` (`19/9`, `p=0.0872`, `p_H=1.0000`) | `+6.67` `[+0.00, +13.33]` (`18/8`, `p=0.0755`) | `+3.12` `[-3.12, +8.75]` (`14/9`, `p=0.4049`, `p_H=1.0000`) | `+0.62` `[-1.88, +3.12]` (`3/2`, `p=1.0000`, `p_H=1.0000`) |
| Stage 3b - Stage 2 (W4 + INT4 PLE deployment from master) | `-4.00` `[-10.67, +2.00]` (`9/15`, `p=0.3075`, `p_H=—`) | `-4.00` `[-10.67, +2.00]` (`9/15`, `p=0.3075`) | `-1.88` `[-6.88, +2.50]` (`6/9`, `p=0.6072`, `p_H=—`) | `+2.50` `[-1.25, +6.25]` (`7/3`, `p=0.3438`, `p_H=—`) |
| Stage 4 - Stage 2 (Total pre-Wave-D deployment quant from master) | `-8.67` `[-15.33, -2.00]` (`8/21`, `p=0.0241`, `p_H=—`) | `-8.00` `[-14.67, -1.33]` (`8/20`, `p=0.0357`) | `-6.88` `[-12.50, -1.25]` (`6/17`, `p=0.0347`, `p_H=—`) | `+0.62` `[-3.12, +4.38]` (`5/4`, `p=1.0000`, `p_H=—`) |
| Stage 5 - Stage 2 (Net post-master delta remaining after Wave-D) | `-2.00` `[-8.00, +4.00]` (`9/12`, `p=0.6636`, `p_H=—`) | `-1.33` `[-7.33, +4.67]` (`10/12`, `p=0.8318`) | `-3.75` `[-9.38, +1.88]` (`8/14`, `p=0.2863`, `p_H=—`) | `+1.25` `[-2.50, +5.00]` (`6/4`, `p=0.7539`, `p_H=—`) |
| Stage 5 - Stage 1 (End-to-end Stock BF16 -> H3-QAT-4, Seed 0) | `+10.00` `[+2.00, +18.00]` (`28/13`, `p=0.0275`, `p_H=—`) | `+0.67` `[-6.67, +7.33]` (`15/14`, `p=1.0000`) | `+1.88` `[-3.75, +7.50]` (`13/10`, `p=0.6776`, `p_H=—`) | `+5.00` `[+1.25, +9.38]` (`10/2`, `p=0.0386`, `p_H=—`) |
| Stage 5 - Stage 3b (H3-QAT-4 vs Trained W4-4 at matched INT4 PLE) | `+2.00` `[-5.33, +9.33]` (`16/13`, `p=0.7111`, `p_H=—`) | `+2.67` `[-4.00, +9.33]` (`16/12`, `p=0.5716`) | `-1.88` `[-6.88, +3.12]` (`7/10`, `p=0.6291`, `p_H=—`) | `-1.25` `[-5.00, +1.88]` (`3/5`, `p=0.7266`, `p_H=—`) |
| Matched W4+INT8: Trained W4-8 - Untrained Stock W4-8 | `+13.33` `[+4.67, +22.00]` (`34/14`, `p=0.0055`, `p_H=0.0386`) | `+1.33` `[-6.67, +8.67]` (`18/16`, `p=0.8642`) | `+3.12` `[-2.50, +8.75]` (`13/8`, `p=0.3833`, `p_H=1.0000`) | `+1.25` `[-1.88, +4.38]` (`4/2`, `p=0.6875`, `p_H=1.0000`) |
| Matched W4+INT4: Trained W4-4 - Untrained Stock W4-4 | `+12.67` `[+4.67, +20.67]` (`30/11`, `p=0.0043`, `p_H=0.0346`) | `-3.33` `[-10.00, +3.33]` (`11/16`, `p=0.4421`) | `+1.25` `[-3.75, +6.88]` (`11/9`, `p=0.8238`, `p_H=1.0000`) | `+0.62` `[-2.50, +3.75]` (`4/3`, `p=1.0000`, `p_H=1.0000`) |
| Ref: Untrained Stock W4-8 - Stock BF16 | `-4.00` `[-12.00, +4.00]` (`16/22`, `p=0.4177`, `p_H=—`) | `-1.33` `[-8.00, +5.33]` (`13/15`, `p=0.8506`) | `-1.88` `[-7.50, +4.38]` (`10/13`, `p=0.6776`, `p_H=—`) | `+3.75` `[+0.00, +8.12]` (`9/3`, `p=0.1460`, `p_H=—`) |
| Ref: Untrained Stock W4-4 - Stock BF16 | `-4.67` `[-12.67, +3.33]` (`15/22`, `p=0.3240`, `p_H=—`) | `+1.33` `[-4.67, +7.33]` (`12/10`, `p=0.8318`) | `+2.50` `[-3.12, +8.12]` (`13/9`, `p=0.5235`, `p_H=—`) | `+5.62` `[+1.25, +10.00]` (`11/2`, `p=0.0225`, `p_H=—`) |
| Ref: Trained W4-4 - Stock BF16 | `+8.00` `[+0.00, +16.00]` (`24/12`, `p=0.0652`, `p_H=—`) | `-2.00` `[-8.67, +4.67]` (`12/15`, `p=0.7011`) | `+3.75` `[-1.88, +9.38]` (`13/7`, `p=0.2632`, `p_H=—`) | `+6.25` `[+1.25, +11.25]` (`14/4`, `p=0.0309`, `p_H=—`) |
| Ref: H3-QAT-4 - Google Official W4 QAT (Seed 0) | `+18.67` `[+11.33, +26.67]` (`34/6`, `p=0.0000`, `p_H=—`) | `-1.33` `[-8.00, +5.33]` (`12/14`, `p=0.8450`) | `+0.62` `[-5.00, +6.25]` (`12/11`, `p=1.0000`, `p_H=—`) | `+6.25` `[+1.88, +11.25]` (`13/3`, `p=0.0213`, `p_H=—`) |

### 3.3 Nominal vs. Holm-Adjusted Statistical Reconciliation

Every headline statistical claim across Seed-0 attribution, 3-seed baselines (`23f`), and Stage-6 protocols is reconciled below so nominal (`raw p < 0.05`) signals are never conflated with Holm-confirmed (`p_holm < 0.05`) findings:

| Scope | Claim / Contrast | Δ pp [95% CI] | Raw `p` | Multiplicity Family | Holm `p` | Reconciled Interpretation |
|---|---|---:|---:|---|---:|---|
| Seed-0 Frozen-710 | S2 - S1: dev_math strict (Master vs Stock BF16) | `+12.00` `[+4.67, +19.33]` | `0.0029` | Family A (m=20) | `0.0587` | `NOMINAL_ONLY_FAILS_HOLM` |
| Seed-0 Frozen-710 | S2 - S1: MMLU-Pro overall (Master vs Stock BF16) | `-0.83` `[-5.83, +4.17]` | `0.8714` | Family B (m=6) | `0.9769` | `NOT_SIGNIFICANT_NO_EQUIVALENCE` |
| Seed-0 Frozen-710 | Matched W4+INT8: dev_math strict (Trained W4-8 vs Stock W4-8) | `+13.33` `[+4.67, +22.00]` | `0.0055` | Family C (m=8) | `0.0386` | `SURVIVES_HOLM` |
| Seed-0 Frozen-710 | Matched W4+INT8: MMLU-Pro overall (Trained W4-8 vs Stock W4-8) | `+2.92` `[-2.50, +8.33]` | `0.3604` | Family C (m=8) | `1.0000` | `NOT_SIGNIFICANT_NO_EQUIVALENCE` |
| Seed-0 Frozen-710 | Matched W4+INT4: dev_math strict (Trained W4-4 vs Stock W4-4) | `+12.67` `[+4.67, +20.67]` | `0.0043` | Family C (m=8) | `0.0346` | `SURVIVES_HOLM` |
| Seed-0 Frozen-710 | Matched W4+INT4: MMLU-Pro overall (Trained W4-4 vs Stock W4-4) | `-2.08` `[-7.08, +3.33]` | `0.5327` | Family C (m=8) | `1.0000` | `NOT_SIGNIFICANT_NO_EQUIVALENCE` |
| Seed-0 Frozen-710 | S4 - S2: MMLU-Pro overall (Pre-Wave-D quant drop from master) | `-7.92` `[-14.58, -1.67]` | `0.0226` | Family B (m=6) | `0.1354` | `NOMINAL_ONLY_FAILS_HOLM` |
| Seed-0 Frozen-710 | S4 - S2: MMLU-Pro Non-STEM (Pre-Wave-D quant drop from master) | `-7.61` `[-14.67, -0.54]` | `0.0488` | Family B (m=6) | `0.2926` | `NOMINAL_ONLY_FAILS_HOLM` |
| Seed-0 Frozen-710 | S4 - S2: dev_math strict (Pre-Wave-D quant drop from master) | `-8.67` `[-15.33, -2.00]` | `0.0241` | Unadjusted cumulative | `—` | `NOMINAL_UNADJUSTED_EXPLORATORY` |
| Seed-0 Frozen-710 | S4 - S2: dev_math relaxed (Pre-Wave-D quant drop from master) | `-8.00` `[-14.67, -1.33]` | `0.0357` | Unadjusted cumulative | `—` | `NOMINAL_UNADJUSTED_EXPLORATORY` |
| Seed-0 Frozen-710 | S5 - S4: MMLU-Pro overall (Wave-D recovery, Seed 0) | `+3.75` `[-2.08, +9.17]` | `0.2529` | Family B (m=6) | `0.8106` | `NOT_SIGNIFICANT_NO_EQUIVALENCE` |
| Seed-0 Frozen-710 | S5 - S4: dev_math strict (Wave-D recovery, Seed 0) | `+6.67` `[+0.00, +13.33]` | `0.0872` | Family A (m=20) | `1.0000` | `NOT_SIGNIFICANT_NO_EQUIVALENCE` |
| Seed-0 Frozen-710 | S5 - S1: dev_math strict (H3-QAT-4 vs Stock BF16, Seed 0) | `+10.00` `[+2.00, +18.00]` | `0.0275` | Unadjusted cumulative | `—` | `NOMINAL_UNADJUSTED_EXPLORATORY` |
| Seed-0 Frozen-710 | S5 - S1: BFCL (H3-QAT-4 vs Stock BF16, Seed 0) | `+5.00` `[+1.25, +9.38]` | `0.0386` | Unadjusted cumulative | `—` | `NOMINAL_UNADJUSTED_EXPLORATORY` |
| 3-Seed Frozen-710 (23f) | H3-QAT-4 - H3-Affine-4: MMLU-Pro overall (Wave-D 3-seed) | `+4.03` `[+0.83, +7.22]` | `0.0102` | 23f Primary (m=12) | `0.0918` | `NOMINAL_ONLY_FAILS_HOLM` |
| 3-Seed Frozen-710 (23f) | Google W4 QAT - Stock BF16: MMLU-Pro overall (3-seed) | `-3.89` `[-7.50, -0.42]` | `0.0294` | 23f Primary (m=12) | `0.2352` | `NOMINAL_ONLY_FAILS_HOLM` |
| 3-Seed Frozen-710 (23f) | H3-QAT-4 - Google W4 QAT: dev_math strict (3-seed) | `+16.89` `[+11.11, +22.89]` | `0.0002` | 23f Primary (m=12) | `0.0024` | `SURVIVES_HOLM` |
| 3-Seed Frozen-710 (23f) | H3-QAT-4 - Google W4 QAT: BFCL (3-seed) | `+7.71` `[+4.38, +11.25]` | `0.0002` | 23f Primary (m=12) | `0.0024` | `SURVIVES_HOLM` |
| Stage 6 (Final-300 B3) | H3 Deep Verified vs Standalone (300 items) | `+6.67` `[+2.15, +11.88]` | `—` | Final-300 B3 Holm | `0.0128` | `SURVIVES_HOLM` |
| Stage 6 (S4 AdvMath-200) | H3 K5 Majority vs Standalone relaxed (200 items) | `+6.50` `[+2.50, +10.50]` | `—` | S4 Primary (m=4) | `0.0060` | `SURVIVES_HOLM` |
| Stage 6 (S1-R 240 roots) | H3 Paired Adaptive Verified vs Matched Random Verified | `+3.33` `[+0.42, +6.67]` | `0.0574` | Single paired control (boot p=0.0352, exact McNemar p=0.0574) | `—` | `BORDERLINE_DISCORDANT_NON_SIG_MCNEMAR` |

---

## 4. Secondary Reference Only: 3-Seed Frozen-710 Means (Strictly Segregated from Single-Seed Stage 2)

> Secondary 3-seed reference ONLY (seeds 0, 1, 2). Never contrasted directly against single-seed Stage-2 conv_w4_bf16_master (n_seeds=1).

| Model (3 Seeds: `0, 1, 2`) | MMLU-Pro Mean ± SD | STEM / Non-STEM | `dev_math` Strict / Relaxed | Boxed / Trunc | IFEval | BFCL |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Stock BF16 (3 seeds) | `69.31% ± 1.58` | `77.38%` / `66.85%` | `51.11%` / `60.00%` | `77.11%` / `6.22%` | `81.46%` | `80.83%` |
| Ref: Untrained Stock W4-8 (3 seeds) | `65.14% ± 0.96` | `67.86%` / `64.31%` | `39.56%` / `53.56%` | `69.33%` / `6.22%` | `80.83%` | `87.50%` |
| Stage 3b: Trained W4-4 (3 seeds) | `64.31% ± 0.24` | `66.07%` / `63.77%` | `55.33%` / `55.56%` | `88.67%` / `10.89%` | `83.75%` | `88.96%` |
| Stage 4: H3-Affine-4 pre-Wave-D (3 seeds) | `60.56% ± 2.14` | `61.90%` / `60.14%` | `54.22%` / `54.67%` | `88.44%` / `10.44%` | `81.04%` | `88.12%` |
| Stage 5: H3-QAT-4 flagship (3 seeds) | `64.58% ± 2.92` | `63.10%` / `65.04%` | `56.44%` / `56.67%` | `90.67%` / `8.89%` | `83.12%` | `88.75%` |
| Ref: Google Official W4 QAT (3 seeds) | `65.42% ± 0.83` | `69.64%` / `64.13%` | `39.56%` / `58.89%` | `60.44%` / `8.44%` | `82.29%` | `81.04%` |

- **3-seed Wave-D recovery (`H3-QAT-4 - H3-Affine-4`, `logs/23f/three_seed_baselines.json`):** MMLU-Pro `+4.03 pp` `[+0.83, +7.22]` (unadjusted `p=0.0102`, Holm `p=0.0918`); `dev_math` strict `+2.22 pp`, relaxed `+2.00 pp`.
- **3-seed end-to-end (`H3-QAT-4 - Stock BF16`, `logs/23e/three_seed_contrasts.json`):** MMLU-Pro `-4.72 pp` `[-8.06, -1.39]`; `dev_math` strict `+5.33 pp` vs relaxed `-3.33 pp`; BFCL `+7.92 pp`.

---

## 5. Stage 6 — Test-Time Verification & Adaptive Compute (Evaluated Separately)

> Stage 6 evaluates test-time verification and adaptive compute on separate multi-candidate protocols and benchmarks (Final-300, S1/S1-R 240 roots, V3-A 120 fresh items, S2 MMLU-Pro-700, S4 AdvMath-200, S5a IFEval/BFCL). It is NOT directly additive onto single-shot Frozen-710 Stages 1-5.

| Stage-6 Evaluation | Population & Protocol | Headline H3-QAT-4 Result | Key Comparator / Control | Mandatory Interpretation Caveat |
|---|---|---|---|---|
| **Final-300 (`B2`/`B3`)** | 300 sealed roots+variants (frozen V2 verifier) | Standalone `88.00%` → Balanced Core `89.33%` → Balanced Verified `93.00%` (`+15/-0`; clean-short-valid STEM `n=110`: `90 → 90` Core → `100` Verified, `10/20` rescued) → Deep Verified `95.33%` | Deep Verified `+6.67 pp [+2.15, +11.88]`, Holm `p=0.0128`; H3 BV false final conf = `7` unique items (`6` pH, `1` series, `6` at K1) | Original `recommended_for_deployment: false` gate strictly preserved; historical Final-300 results never altered retroactively |
| **S1 Live Conditional** | 240 Final-300 roots (operational replication, V2 verifier) | Standalone `88.33%` → BV **`95.42%`** (`229/240`, `335.424 s`, `p50=11.8285 s`) | vs Standalone `+7.08 pp [3.75, 10.83]` (McNemar `p=0.0002`); vs Fixed K3 `+3.33 pp [0.42, 6.25]` (`p=0.0386`, `-52.21%` tok, `-15.74%` wall); vs Google W4 BV `94.17% / 388.016 s` (`+1.25 pp`, `-13.55%` wall) | Descriptive operational replication & operating-point dominance only; not formal non-inferiority or held-out superiority |
| **S1-R Verified-Random Control** | 240 roots (uncensored, concurrently paired H3, `0` cap-blocked calls) | Adaptive Verified **`94.17%`** (`226/240`) vs Random Verified `90.83%` (`218/240`) | `+3.33 pp [0.42, 6.67]`, exact McNemar `p=0.0574` (`11/3`); Google W4 MRV `85.83%`, BF16 MRV `88.33%` | Same `mean_candidates=1.217`, but Adaptive used `+8.67%` tokens & `+17.70%` wall time (`40/240` identical `c0`); not equal compute or definitive superiority |
| **V3-A Fresh Validation** | 120 fresh blind items (`40` pH, `40` series, `40` controls; live Sandbox) | **`PROMOTED`** (5/5 gates on H3 & BF16): H3 full-pool false conf `14/227 → 0/291` (`p=0.0020`), BV acc `91.67% → 91.67%`, tokens `-6.41%` | BF16 false conf `9/225 → 0/291`, acc `94.17% → 96.67%` (`+3/-0`), controls `100%` identical | Targeted-family generalization only; `0` false conf in `n=120` is not proof of perfection; historical Final-300 V2 results (`7` H3 false conf, `recommended_for_deployment: false`) unaltered |
| **S2 MMLU-Pro-700** | 700 items, `K=3` candidate pool | Standalone `61.71%` → K3 maj `63.71%` / K3 conf `64.71%` / Adaptive Core `63.00%` (Oracle pass@3 `75.14%`, non-deployable) | `ECE=Brier=0.3581` (post-CoT saturation); AUROC `p_opt_chosen=0.5041`, `answer_span=0.6496`, `seq_mean_lp=0.7242` | General-intelligence deficit preserved; no strong calibration claim; `seq_mean_lp` AUROC is exploratory future work only |
| **S4 AdvMath-200** | 200 items, `K=5` pool (MATH-500 L5, Omni-MATH, TheoremQA) | Standalone `29.50%` strict / `30.50%` relaxed → K5 maj `36.50%` / `37.00%` (`+6.50 pp [2.50, 10.50]`, Holm `p=0.006`) | BF16 retains higher accuracy (`39.00%` → `44.50%` relaxed) & oracle ceiling | Oracle pass@5 (`44.00%`) is non-deployable; BF16 remains stronger on frontier math |
| **S5a IFEval / BFCL** | 327 IFEval + 300 BFCL single-turn | IFEval `79.51%` → Fast Core **`87.46%`** (`+26/-0`) → K3 `88.07%`; BFCL **`90.00%`** → K3 `91.00%` | Standalone BFCL: Google W4 `85.67%`, BF16 `84.00%`; `100%` native Gemma-4 tool syntax on all emitted calls | Single-turn BFCL subset only; do not generalize to full agentic or multi-turn capability |

---

## 6. Option C Continuous-Master Reproducibility Provenance

- **Diagnostic Distinction:** Evaluates the continuous BF16 master weights of Stage-1 conv_w4_23 (trained under live symmetric W4 g=64 STE fake-quantization, NOT pure unquantized BF16 SFT) overlaid onto stock BF16 without deployment quantization. Continuous-master inference is explicitly distinct from the fake-quantized training policy and from W4-8 / W4-4 / H3-QAT-4 deployment quantization.
- **Pinned Base Model:** `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`
- **HF Jobs Settled Spend:** Attempt 1 ([`6b1bbe9b1d2c2e31c0b5f57e`](https://huggingface.co/jobs/johannn05/6b1bbe9b1d2c2e31c0b5f57e), `36 s` running / `42 s` total, `$0.0275` / `$0.0321`, schema guard abort) + Attempt 2 ([`6b1bc1c81d2c2e31c0b604d0`](https://huggingface.co/jobs/johannn05/6b1bc1c81d2c2e31c0b604d0), `480 s` running / `486 s` total, `$0.3667` / `$0.3713`, `COMPLETED`) = **`$0.3942` running / `$0.4033` total** (`<= $0.83` cap; `0` full-model uploads).
- **Cryptographic & Runtime Invariants:**
  - `decoder_master.safetensors`: `7,780,467,752 B`, SHA-256 `acb4226fb2416cbc4b5748367d495876765b3a37fb28c3cda50af6d7b18c9b55`.
  - Decoder overlay: `258/258` BF16 tensors changed (`stock 8ce691dfcbdc4d50... -> merged b84b40eed8e3fdf2...`); `1872/1872` non-decoder tensors verified byte-identical (`2130` total tensors, `15,992,595,884 B`).
  - Unquantized serving verified: `config_has_quantization_config=False`, `packed_quantized_keys_count=0`, `deployment_quantization_absent=True`, vLLM `quantization=None`, loaded weights `15.20 GiB`.
  - Frozen-710 Seed-0 queue gate: **`7/7` PASSED** (`frozen_requests_sha256=138ca5da059a5c8d...`, `completions_sha256=403c1e781a2d6105...`, `710/710` answered, `0` failed, `1,111,704` tokens at `4374.1 tok/s`).
- **Preserved Artifacts:** Tracked compact JSONs in Git (`logs/23_w4/unified_six_stage_attribution.json`, `logs/23_w4/conv_w4_bf16_master_seed0_contrasts.json`, `logs/23_w4/conv_w4_bf16_master_mmlu_bfcl_paired.json`, `logs/23_w4/conv_w4_bf16_master_seed0_queue_gate.json`, `artifacts/conv_w4_23/bf16_master_diag/bf16_master_eval_report.json`, `artifacts/conv_w4_23/bf16_master_diag/conv_w4_bf16_master_seed0.summary.json`); full `10.88 MB` completions preserved in private HF bucket (`hf://buckets/johannn05/edgethink-artifacts/conv_w4_23/bf16_master_diag/conv_w4_bf16_master_seed0.completions.jsonl`).

---

## 7. Companion Pooled-710 Contrasts, Flat CSV & V3-A Closure Cross-Reference (Reconciled)

> **Metric Distinction Guardrail (CRITICAL):** Sections 1–4 above report **canonical per-capability suite accuracy** (`MMLU-Pro n=240`, `MMLU STEM n=56`, `MMLU Non-STEM n=184`, `dev_math n=150`, `IFEval n=160`, `BFCL n=160`). The companion supplement (`scripts/edgethink/post_training_attribution.py`, `docs/POST_TRAINING_ATTRIBUTION_ANALYSIS.md`, `logs/post_training_attribution_report.json`, and 118-row flat CSV `logs/post_training_attribution_table.csv`) additionally computes **Pooled-710 composite accuracy** (`n=710 = 160 IFEval + 240 MMLU-Pro + 150 dev_math + 160 BFCL`). **Pooled-710 accuracy MUST NEVER be conflated with MMLU-Pro (`n=240`) accuracy:** Pooled-710 mixes `dev_math` boxing/formatting lifts (`+12.00 pp` strict in Stage 2) and BFCL gains (`+3.75 pp` to `+7.92 pp`) with MMLU-Pro deficits (`-0.83 pp` to `-5.00 pp` Seed-0; `-4.72 pp` 3-seed).

| Reconciled Pooled-710 Contrast (`n=710`, Companion Supplement) | Seeds | Pooled-710 Strict (A -> B, Delta [95% CI], resc/regr, McNemar p / Family-9 Holm p) | Contrast With Per-Capability MMLU-Pro (`n=240`) |
|---|---|---|---|
| **Untrained Stock W4-8 - Stock BF16** | Seed-0 / 3-seed | S0: `69.58% -> 68.17%` (`-1.41 pp [-4.37, +1.55]`, `p=0.3952`, Holm `1.00`)<br>3s: `70.80% -> 68.31%` (**`-2.49 pp [-4.46, -0.52]`**, `p_boot=0.0146`) | MMLU-Pro: `-2.92 pp` (S0) / `-4.17 pp` (3s) |
| **Untrained Stock W4-4 - Stock BF16** | Seed-0 *(3-seed UNAVAILABLE)* | `69.58% -> 70.00%` (`+0.42 pp [-2.54, +3.38]`, `p=0.8482`, Holm `1.00`) | MMLU-Pro: `-1.25 pp` (S0) |
| **Stage 2 Master - Stage 1 Stock BF16** *(CONFOUNDED: W4-STE, not pure BF16 SFT)* | Seed-0 *(3-seed UNAVAILABLE)* | `69.58% -> 73.94%` (**`+4.37 pp [+1.55, +7.18]`**, `68/37`, `p=0.0032`, **Holm `0.0225`**) | MMLU-Pro: `-0.83 pp` (`p=0.8714`); lift driven by `dev_math` strict (`+12.00 pp`) & IFEval (`+5.62 pp`) |
| **Trained W4-8 - Stock W4-8** | Seed-0 *(3-seed UNAVAILABLE)* | `68.17% -> 72.96%` (**`+4.79 pp [+1.83, +7.89]`**, `76/42`, `p=0.0022`, **Holm `0.0179`**) | MMLU-Pro: `+2.92 pp` (`p=0.3604`); `dev_math` strict `+13.33 pp` (Holm-C `0.0386`) |
| **Trained W4-4 - Stock W4-4** | Seed-0 *(3-seed UNAVAILABLE)* | `70.00% -> 72.39%` (`+2.39 pp [-0.42, +5.35]`, `63/46`, `p=0.1250`, Holm `0.6250`) | MMLU-Pro: `-2.08 pp` (`p=0.5327`); `dev_math` strict `+12.67 pp` (Holm-C `0.0346`) |
| **Stage 3a/3b - Stage 2 Master (Pure W4-8 / W4-4 Packing)** | Seed-0 | W4-8: `-0.99 pp` (`p=0.5467`); W4-4: `-1.55 pp` (`p=0.3197`) | MMLU-Pro: `+0.83 pp` (W4-8) / `-2.50 pp` (W4-4) |
| **Stage 4 H3-Affine-4 - Stage 2 Master** *(H3-Affine-4 descends from Stage-1 master; NOT untrained)* | Seed-0 | `73.94% -> 68.03%` (**`-5.92 pp [-9.01, -2.82]`**, `41/83`, **`p=0.0002`**, **Holm `0.0018`**) | MMLU-Pro: `-7.92 pp` (nominal `p=0.0226`, Holm-B `p=0.1354`) |
| **Stage 5 H3-QAT-4 - Stage 4 H3-Affine-4 (Wave-D)** | Seed-0 / 3-seed | S0: `68.03% -> 71.55%` (**`+3.52 pp [+0.70, +6.34]`**, `p=0.0187`, Holm `0.1124`)<br>3s: `70.05% -> 72.49%` (**`+2.44 pp [+0.84, +4.04]`**, `p_boot=0.0028`) | MMLU-Pro: `+3.75 pp` (S0, `p=0.2529`) / `+4.03 pp` (3s, nominal `p=0.0102`, 23f Holm `0.0918`) |

- **V3-A Statistical & Denominator Closure (`logs/v3a_statistical_closure.json`, `docs/V3A_STATISTICAL_AND_TEST_CLOSURE.md`):** On the separate 120-item targeted validation set (replay only, 2 synthetic families + 40 controls), `95/95` H3 and `96/96` BF16 denominator conservation checks pass. Observed `0/120` V3-A false confirmations yield exact Clopper-Pearson 95% upper bounds of **`<= 3.03%` (two-sided) / `<= 2.47%` (one-sided)** unconditionally (`n=120`) and **`<= 3.39%` (2s) / `<= 2.76%` (1s)** conditionally on confirmed items (`n_conf=107` for H3 full pool; `0/30 -> <= 11.57%` 2s on pH-40; `0/28 -> <= 12.34%` 2s on H3 active BV pH-40). Full-pool false-confirmation reduction (`7 -> 0` on H3, exact McNemar `p=0.015625`; `6 -> 0` on BF16, `p=0.03125`) establishes targeted-family soundness only and does **not** prove broad-domain verifier generalization.
