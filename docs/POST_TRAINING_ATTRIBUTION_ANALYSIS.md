# Unified Post-Training and Inference-Time Attribution Analysis (Pooled-710 & Flat-CSV Companion Supplement)

> **Canonical Reference:** For the canonical six-stage, per-capability attribution analysis (separating `MMLU-Pro n=240`, `MMLU STEM n=56`, `MMLU Non-STEM n=184`, `dev_math n=150`, `IFEval n=160`, `BFCL n=160`, Family A/B/C Holm reconciliations, and Option C provenance), see `docs/UNIFIED_POST_TRAINING_ATTRIBUTION.md` (`logs/23_w4/unified_six_stage_attribution.json`). This companion report and its 118-row flat CSV (`logs/post_training_attribution_table.csv`) add Pooled-710 (`n=710`) composite contrasts and V2-vs-V3-A slice-level exact McNemar tables. **Never conflate Pooled-710 composite accuracy with MMLU-Pro (`n=240`) accuracy.**

- **Schema:** `edgethink.post_training_attribution.v1`
- **Generated (UTC):** `2026-12-11T10:23:37.685085+00:00`
- **Owner gold accessed:** `false` (all Frozen-710 contrasts computed directly from archived non-sealed item-level reports; sealed Final-300 / S1 / V3-A contrasts ingested strictly from owner-scored aggregate reports)

## 1. Lineage, Population, Seed & Grader Audit

| Arm | Stage | Parent Checkpoint | Trained? | Format / PLE | Archived Seeds | Seed-0 Pooled-710 (Strict / Relaxed) | Seed-0 dev_math (Strict / Relaxed) |
|---|---|---|---|---|---|---|---|
| `stock_bf16` | `untrained_stock` | `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` | No | BF16 (unquantized) / BF16 | 0,1,2 | 69.58% / 71.69% | 46.67% / 56.67% |
| `stock_w4_8` | `untrained_ptq` | `stock_bf16` | No | Symmetric W4 Marlin (168 core linear layers) / INT8 | 0,1,2 | 68.17% / 70.85% | 42.67% / 55.33% |
| `stock_w4_4` | `untrained_ptq` | `stock_bf16` | No | Symmetric W4 Marlin (168 core linear layers) / INT4 | 0 | 70.00% / 73.38% | 42.00% / 58.00% |
| `stage1_bf16_master` | `stage1_w4_ste_qat_master` | `stock_bf16` | Yes | BF16 unquantized export of W4-STE-trained Stage-1 master (acb4226f) / BF16 | 0 | 73.94% / 73.94% | 58.67% / 58.67% |
| `trained_w4_8` | `stage1_w4_ste_qat_packed` | `stage1_bf16_master` | Yes | Symmetric W4 Marlin (168 core linear layers) / INT8 | 0 | 72.96% / 73.10% | 56.00% / 56.67% |
| `trained_w4_4` | `stage1_w4_ste_qat_packed` | `stage1_bf16_master` | Yes | Symmetric W4 Marlin (168 core linear layers) / INT4 | 0,1,2 | 72.39% / 72.39% | 54.67% / 54.67% |
| `h3_affine_4` | `stage1_trained_master_plus_h3_ptq` | `stage1_bf16_master` | Yes | Mixed W3/W4 (42 W3 affine Humming down_proj + 126 W4 Marlin) / INT4 | 0,1,2 | 68.03% / 68.17% | 50.00% / 50.67% |
| `h3_qat_4` | `stage2_h3_affine_qat` | `h3_affine_4` | Yes | Mixed W3/W4 (42 W3 affine Humming down_proj + 126 W4 Marlin) / INT4 | 0,1,2 | 71.55% / 71.69% | 56.67% / 57.33% |
| `google_w4_qat` | `external_official_qat` | `google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa` | Yes | Google official W4A16 CT Marlin (253 layers) / BF16 (unquantized) | 0,1,2 | 67.04% / 71.41% | 38.00% / 58.67% |

### Critical Lineage & Confounding Disclosures

1. **`H3-Affine-4` (`conv_w4_h3_affine_ple_int4`) is NOT an untrained control:** it already descends from the trained Stage-1 continuous master (`conv_w4_bf16_master`, `acb4226f`). Contrasts `Stage-1 Master -> H3-Affine-4` isolate the Wave-C H3 compression shock on the trained master; `H3-Affine-4 -> H3-QAT-4` isolates Stage-2 Wave-D H3-QAT incremental recovery.
2. **`Stage-1 Continuous BF16 Master` (`conv_w4_bf16_master`) is NOT pure unquantized BF16 SFT:** it consists of the unquantized BF16 shadow weights produced under W4 STE QAT + SFT/KL.
3. **Inference-seed provenance note:** All Frozen-710 runs used identical `vllm-offline`, `sympy` math grader, `max_new_tokens=8192`, `temperature=1.0`, `top_p=0.95`, `top_k=64`, and verified identical 710 item IDs/order. For rescored 3-seed arms (`Trained W4-4`, `H3-Affine-4`, `H3-QAT-4`, `Google W4 QAT`), `summary.json` recorded default `seed=0`, while direct text comparison confirms distinct stochastic draws across `seed0`, `seed1`, and `seed2`. Single-seed arms (`Stock W4-4`, `Stage-1 BF16 Master`, `Trained W4-8`) are explicitly marked `UNAVAILABLE` for 3-seed contrasts.
4. **Fixed-checkpoint variance & multiplicity:** All bootstrap CIs resample prompts with checkpoints fixed (no training-seed variance). Nine Seed-0 post-training contrasts across 7 metrics carry substantial multiplicity; Holm-Bonferroni adjusted p-values (family of 9 primary Seed-0 contrasts per metric) are reported alongside nominal exact McNemar p-values.

## 2. Post-Training Attribution Table — Frozen-710 (Pooled-710 Strict & dev_math Strict/Relaxed)

| Contrast | Seeds | Pooled-710 Strict (A -> B, Delta [95% CI], resc/regr, McNemar p / Holm p) | dev_math Strict (Delta [95% CI], McNemar p) | dev_math Relaxed (Delta [95% CI], McNemar p) | Confounding Status |
|---|---|---|---|---|---|
| `C1a_stock_bf16_vs_stock_w4_8_seed0` | Seed-0 | 69.58% -> 68.17% (**-1.41 pp** [-4.37, +1.55], 51/61, McN p=0.3952 / Holm=1.0000) | -4.00 pp [-12.00, +4.00] (McN p=0.4177) | -1.33 pp [-8.00, +5.33] (McN p=0.8506) | `CLEAN_UNCONFOUNDED_PTQ` |
| `C1a_stock_bf16_vs_stock_w4_8_3seed` | 3-seed | 70.80% -> 68.31% (**-2.49 pp** [-4.46, -0.52], p_boot=0.0112; s0 McN 51/61 p=0.3952) | -11.56 pp [-16.00, -7.11] (p_boot=0.0002) | -6.44 pp [-10.22, -2.67] (p_boot=0.0004) | `CLEAN_UNCONFOUNDED_PTQ` |
| `C1b_stock_bf16_vs_stock_w4_4_seed0` | Seed-0 | 69.58% -> 70.00% (**+0.42 pp** [-2.54, +3.38], 56/53, McN p=0.8482 / Holm=1.0000) | -4.67 pp [-12.67, +3.33] (McN p=0.3240) | +1.33 pp [-4.67, +7.33] (McN p=0.8318) | `CLEAN_UNCONFOUNDED_PTQ` |
| `C1b_stock_bf16_vs_stock_w4_4_3seed` | UNAVAILABLE | *UNAVAILABLE* (3-seed pairing requires 3 archived seeds on both arms; archived seeds: stock_bf16=3, stock_w4_4=1.) | — | — | `UNAVAILABLE_SINGLE_SEED_ARCHIVE` |
| `C2_stock_bf16_vs_stage1_bf16_master_seed0` | Seed-0 | 69.58% -> 73.94% (**+4.37 pp** [+1.55, +7.18], 68/37, McN p=0.0032 / Holm=0.0225) | +12.00 pp [+4.67, +19.33] (McN p=0.0029) | +2.00 pp [-4.00, +8.00] (McN p=0.6636) | `CONFOUNDED_STE_NOT_PURE_BF16_SFT` |
| `C3_stock_w4_8_vs_trained_w4_8_seed0` | Seed-0 | 68.17% -> 72.96% (**+4.79 pp** [+1.83, +7.89], 76/42, McN p=0.0022 / Holm=0.0179) | +13.33 pp [+4.67, +22.00] (McN p=0.0055) | +1.33 pp [-6.00, +8.67] (McN p=0.8642) | `CLEAN_MATCHED_PRECISION_STAGE1_EFFECT` |
| `C4_stock_w4_4_vs_trained_w4_4_seed0` | Seed-0 | 70.00% -> 72.39% (**+2.39 pp** [-0.42, +5.35], 63/46, McN p=0.1250 / Holm=0.6250) | +12.67 pp [+4.67, +20.67] (McN p=0.0043) | -3.33 pp [-10.00, +3.33] (McN p=0.4421) | `CLEAN_MATCHED_PRECISION_STAGE1_EFFECT` |
| `C5a_stage1_master_vs_trained_w4_8_seed0` | Seed-0 | 73.94% -> 72.96% (**-0.99 pp** [-3.66, +1.69], 46/53, McN p=0.5467 / Holm=1.0000) | -2.67 pp [-9.33, +4.00] (McN p=0.5572) | -2.00 pp [-8.67, +4.67] (McN p=0.6900) | `CLEAN_PURE_QUANTIZATION_DROP_ON_TRAINED_MASTER` |
| `C5b_stage1_master_vs_trained_w4_4_seed0` | Seed-0 | 73.94% -> 72.39% (**-1.55 pp** [-4.37, +1.27], 45/56, McN p=0.3197 / Holm=1.0000) | -4.00 pp [-10.00, +2.00] (McN p=0.3075) | -4.00 pp [-10.67, +2.00] (McN p=0.3075) | `CLEAN_PURE_QUANTIZATION_DROP_ON_TRAINED_MASTER` |
| `C6_stage1_master_vs_h3_affine_4_seed0` | Seed-0 | 73.94% -> 68.03% (**-5.92 pp** [-9.01, -2.82], 41/83, McN p=0.0002 / Holm=0.0018) | -8.67 pp [-16.00, -2.00] (McN p=0.0241) | -8.00 pp [-14.67, -1.33] (McN p=0.0357) | `CONFOUNDED_IF_MISLABELED_UNTRAINED_CLEAN_AS_POST_STAGE1_BRIDGE` |
| `C7_h3_affine_4_vs_h3_qat_4_seed0` | Seed-0 | 68.03% -> 71.55% (**+3.52 pp** [+0.70, +6.34], 65/40, McN p=0.0187 / Holm=0.1124) | +6.67 pp [+0.00, +13.33] (McN p=0.0872) | +6.67 pp [+0.00, +13.33] (McN p=0.0755) | `CLEAN_STAGE2_H3_QAT_RECOVERY_FROM_TRAINED_BRIDGE` |
| `C7_h3_affine_4_vs_h3_qat_4_3seed` | 3-seed | 70.05% -> 72.49% (**+2.44 pp** [+0.84, +4.04], p_boot=0.0040; s0 McN 65/40 p=0.0187) | +2.22 pp [-1.56, +6.22] (p_boot=0.2680) | +2.00 pp [-2.00, +6.00] (p_boot=0.3184) | `CLEAN_STAGE2_H3_QAT_RECOVERY_FROM_TRAINED_BRIDGE` |
| `S_e2e_stock_bf16_vs_h3_qat_4_3seed` | 3-seed | 70.80% -> 72.49% (**+1.69 pp** [-0.33, +3.66], p_boot=0.0996; s0 McN 70/56 p=0.2467) | +5.33 pp [+0.00, +10.44] (p_boot=0.0470) | -3.33 pp [-8.00, +1.33] (p_boot=0.1672) | `COMPOSITE_END_TO_END_NET_EFFECT` |
| `S_e2e_google_w4_qat_vs_h3_qat_4_3seed` | 3-seed | 67.28% -> 72.49% (**+5.21 pp** [+3.05, +7.42], p_boot=0.0002; s0 McN 80/48 p=0.0059) | +16.89 pp [+11.33, +22.67] (p_boot=0.0002) | -2.22 pp [-6.67, +2.22] (p_boot=0.3316) | `EXTERNAL_BASELINE_DIFFERENT_TRAINING_AND_MEMORY` |

## 3. Suite-Level Breakdown — Frozen-710 (IFEval, MMLU-Pro non-math, BFCL Tool Use)

| Contrast | IFEval (n=160) Delta [95% CI] (McNemar p) | MMLU-Pro non-math (n=240) Delta [95% CI] (McNemar p) | BFCL Tool Use (n=160) Delta [95% CI] (McNemar p) |
|---|---|---|---|
| `C1a_stock_bf16_vs_stock_w4_8_seed0` | -1.88 pp [-7.50, +3.75] (McN p=0.6776) | -2.92 pp [-7.92, +2.08] (McN p=0.3368) | +3.75 pp [+0.00, +8.12] (McN p=0.1460) |
| `C1a_stock_bf16_vs_stock_w4_8_3seed` | -0.62 pp [-4.17, +2.71] (p_boot=0.7313) | -4.17 pp [-7.92, -0.42] (p_boot=0.0278) | +6.67 pp [+3.33, +10.00] (p_boot=0.0002) |
| `C1b_stock_bf16_vs_stock_w4_4_seed0` | +2.50 pp [-3.12, +8.12] (McN p=0.5235) | -1.25 pp [-6.25, +3.75] (McN p=0.7428) | +5.62 pp [+1.25, +10.00] (McN p=0.0225) |
| `C2_stock_bf16_vs_stage1_bf16_master_seed0` | +5.62 pp [+0.62, +10.62] (McN p=0.0636) | -0.83 pp [-5.83, +4.17] (McN p=0.8714) | +3.75 pp [-0.62, +8.12] (McN p=0.1796) |
| `C3_stock_w4_8_vs_trained_w4_8_seed0` | +3.12 pp [-2.50, +8.75] (McN p=0.3833) | +2.92 pp [-2.50, +7.92] (McN p=0.3604) | +1.25 pp [-1.88, +4.38] (McN p=0.6875) |
| `C4_stock_w4_4_vs_trained_w4_4_seed0` | +1.25 pp [-4.38, +6.88] (McN p=0.8238) | -2.08 pp [-7.50, +2.92] (McN p=0.5327) | +0.62 pp [-2.50, +3.75] (McN p=1.0000) |
| `C5a_stage1_master_vs_trained_w4_8_seed0` | -4.38 pp [-10.00, +0.62] (McN p=0.1671) | +0.83 pp [-4.58, +6.25] (McN p=0.8804) | +1.25 pp [-2.50, +5.00] (McN p=0.7539) |
| `C5b_stage1_master_vs_trained_w4_4_seed0` | -1.88 pp [-6.88, +2.50] (McN p=0.6072) | -2.50 pp [-8.33, +3.33] (McN p=0.4885) | +2.50 pp [-1.25, +6.25] (McN p=0.3438) |
| `C6_stage1_master_vs_h3_affine_4_seed0` | -6.88 pp [-12.50, -1.25] (McN p=0.0347) | -7.92 pp [-14.17, -1.67] (McN p=0.0226) | +0.62 pp [-3.12, +4.38] (McN p=1.0000) |
| `C7_h3_affine_4_vs_h3_qat_4_seed0` | +3.12 pp [-2.50, +9.38] (McN p=0.4049) | +3.75 pp [-2.08, +9.58] (McN p=0.2529) | +0.62 pp [-1.88, +3.12] (McN p=1.0000) |
| `C7_h3_affine_4_vs_h3_qat_4_3seed` | +2.08 pp [-1.67, +6.04] (p_boot=0.3036) | +4.03 pp [+0.83, +7.22] (p_boot=0.0128) | +0.62 pp [-0.42, +1.67] (p_boot=0.3248) |
| `S_e2e_stock_bf16_vs_h3_qat_4_3seed` | +1.67 pp [-2.08, +5.42] (p_boot=0.4120) | -4.72 pp [-8.06, -1.39] (p_boot=0.0048) | +7.92 pp [+4.58, +11.25] (p_boot=0.0002) |
| `S_e2e_google_w4_qat_vs_h3_qat_4_3seed` | +0.83 pp [-3.33, +5.00] (p_boot=0.7159) | -0.83 pp [-4.44, +2.78] (p_boot=0.6585) | +7.71 pp [+4.38, +11.25] (p_boot=0.0002) |

## 4. Descriptive Recovery Fractions (Point-Estimate Ratios Only)

| Recovery Quantity | Baseline -> Degraded -> Recovered | Initial Drop | Gain | Descriptive Recovery % |
|---|---|---|---|---|
| Stage-1 recovery of Stock W4-8 PTQ drop (Pooled-710 strict, Seed-0) | 69.58% -> 68.17% -> 72.96% | +1.41 pp | +4.79 pp | 340.0% |
| Stage-1 recovery of Stock W4-4 PTQ drop (Pooled-710 strict, Seed-0) | 69.58% -> 70.00% -> 72.39% | -0.42 pp | +2.39 pp | -566.7% |
| Stage-2 H3-QAT recovery of Wave-C H3-Affine-4 shock (Pooled-710 strict, Seed-0) | 73.94% -> 68.03% -> 71.55% | +5.92 pp | +3.52 pp | 59.5% |
| Stage-1 recovery of Stock W4-8 PTQ drop (Pooled-710 relaxed-math, Seed-0) | 71.69% -> 70.85% -> 73.10% | +0.84 pp | +2.25 pp | 266.7% |
| Stage-1 recovery of Stock W4-4 PTQ drop (Pooled-710 relaxed-math, Seed-0) | 71.69% -> 73.38% -> 72.39% | -1.69 pp | -0.99 pp | 58.3% |
| Stage-2 H3-QAT recovery of Wave-C H3-Affine-4 shock (Pooled-710 relaxed-math, Seed-0) | 73.94% -> 68.17% -> 71.69% | +5.77 pp | +3.52 pp | 61.0% |
| Stage-1 recovery of Stock W4-8 PTQ drop (dev_math strict, Seed-0) | 46.67% -> 42.67% -> 56.00% | +4.00 pp | +13.33 pp | 333.3% |
| Stage-1 recovery of Stock W4-4 PTQ drop (dev_math strict, Seed-0) | 46.67% -> 42.00% -> 54.67% | +4.67 pp | +12.67 pp | 271.4% |
| Stage-2 H3-QAT recovery of Wave-C H3-Affine-4 shock (dev_math strict, Seed-0) | 58.67% -> 50.00% -> 56.67% | +8.67 pp | +6.67 pp | 76.9% |
| Stage-1 recovery of Stock W4-8 PTQ drop (dev_math relaxed, Seed-0) | 56.67% -> 55.33% -> 56.67% | +1.33 pp | +1.33 pp | 100.0% |
| Stage-1 recovery of Stock W4-4 PTQ drop (dev_math relaxed, Seed-0) | 56.67% -> 58.00% -> 54.67% | -1.33 pp | -3.33 pp | 250.0% |
| Stage-2 H3-QAT recovery of Wave-C H3-Affine-4 shock (dev_math relaxed, Seed-0) | 58.67% -> 50.67% -> 57.33% | +8.00 pp | +6.67 pp | 83.3% |

## 5. Inference-Time Attribution — H3 Standalone vs Balanced Verified V2

| Source & Population | Standalone -> BV V2 | Delta [95% CI] | Rescues / Regressions | Exact McNemar / Clustered p | Scope & Confounding Status |
|---|---|---|---|---|---|
| **S1 Live Operational Replication** (Final-300 roots, n=240) | 88.33% -> 95.42% | **+7.08 pp** [+3.75, +10.83] | 19/2 | McNemar p=0.000221 | `CLEAN_LIVE_PAIRED_PROMPT_REPLICATION` |
| **Final-300 Primary Replay** (240 roots, 38 families; direct CI unavailable without gold) | 88.75% -> 93.33% | **+4.58 pp** (Core +1.67 [+0.00,+3.75] + Ver +2.92 [+0.00,+7.52]) | UNAVAILABLE (sealed) | Core p_fc=0.0874; Ver p_fc=0.0914 (root p=0.0008) | `CLEAN_SEALED_PRIMARY_CONFIRMATORY` |
| **Cal-36 B1-R Screening** (n=36, 25 families) | 80.56% -> 91.67% | +11.11 pp (CI UNAVAILABLE) | 4/0 | McNemar p=0.1250 | `CONFOUNDED_CALIBRATION_SELECTION` |
| **V3-A Validation Set** (separate targeted n=120) | 84.17% -> 91.67% | +7.50 pp (paired CI UNAVAILABLE) | UNAVAILABLE | UNAVAILABLE | `SEPARATE_TARGETED_POPULATION_REPLAY` |

## 6. Verifier Attribution — V2 vs V3-A (Separate 120-Item Targeted Validation Population, Replay Only)

| Model & Slice (n) | BV Accuracy (V2 -> V3-A, Delta [95% CI], resc/regr, McNemar p) | Full-Pool False-Conf Items (V2 -> V3-A, Delta [95% CI], McNemar p) | Active BV False-Conf Items (V2 -> V3-A, McNemar p) | Tokens/Item Delta [95% CI] |
|---|---|---|---|---|
| `h3_qat_4` / `overall_120` (120) | 91.67% -> 91.67% (+0.00 pp [+0.00, +0.00], 0/0, p=1.0000) | 7 -> 0 (-5.83 pp [-10.00, -1.67], p=0.015625) | 5 -> 0 (p=0.062500) | -208.9 [-391.4, -54.1] |
| `h3_qat_4` / `targeted_combined_80` (80) | 88.75% -> 88.75% (+0.00 pp [+0.00, +0.00], 0/0, p=1.0000) | 7 -> 0 (-8.75 pp [-15.00, -2.50], p=0.015625) | 5 -> 0 (p=0.062500) | -313.4 [-581.5, -83.8] |
| `h3_qat_4` / `ph_strong_acid_base_mix_40` (40) | 80.00% -> 80.00% (+0.00 pp [+0.00, +0.00], 0/0, p=1.0000) | 6 -> 0 (-15.00 pp [-27.50, -5.00], p=0.031250) | 5 -> 0 (p=0.062500) | -102.2 [-409.4, +172.8] |
| `h3_qat_4` / `arith_geom_series_40` (40) | 97.50% -> 97.50% (+0.00 pp [+0.00, +0.00], 0/0, p=1.0000) | 1 -> 0 (-2.50 pp [-7.50, +0.00], p=1.000000) | 0 -> 0 (p=1.000000) | -524.5 [-939.5, -169.8] |
| `h3_qat_4` / `unaffected_control_40` (40) | 97.50% -> 97.50% (+0.00 pp [+0.00, +0.00], 0/0, p=1.0000) | 0 -> 0 (+0.00 pp [+0.00, +0.00], p=1.000000) | 0 -> 0 (p=1.000000) | +0.0 [+0.0, +0.0] |
| `stock_bf16` / `overall_120` (120) | 94.17% -> 96.67% (+2.50 pp [+0.00, +5.83], 3/0, p=0.2500) | 6 -> 0 (-5.00 pp [-9.17, -1.67], p=0.031250) | 4 -> 0 (p=0.125000) | -231.9 [-434.4, -54.2] |
| `stock_bf16` / `targeted_combined_80` (80) | 91.25% -> 95.00% (+3.75 pp [+0.00, +8.75], 3/0, p=0.2500) | 6 -> 0 (-7.50 pp [-13.75, -2.50], p=0.031250) | 4 -> 0 (p=0.125000) | -347.9 [-652.7, -91.7] |
| `stock_bf16` / `ph_strong_acid_base_mix_40` (40) | 87.50% -> 90.00% (+2.50 pp [+0.00, +7.50], 1/0, p=1.0000) | 6 -> 0 (-15.00 pp [-27.50, -5.00], p=0.031250) | 4 -> 0 (p=0.125000) | -13.4 [-283.6, +249.3] |
| `stock_bf16` / `arith_geom_series_40` (40) | 95.00% -> 100.00% (+5.00 pp [+0.00, +12.50], 2/0, p=0.5000) | 0 -> 0 (+0.00 pp [+0.00, +0.00], p=1.000000) | 0 -> 0 (p=1.000000) | -682.4 [-1207.1, -245.2] |
| `stock_bf16` / `unaffected_control_40` (40) | 100.00% -> 100.00% (+0.00 pp [+0.00, +0.00], 0/0, p=1.0000) | 0 -> 0 (+0.00 pp [+0.00, +0.00], p=1.000000) | 0 -> 0 (p=1.000000) | +0.0 [+0.0, +0.0] |
