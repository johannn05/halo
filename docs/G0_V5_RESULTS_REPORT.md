# G0 v5 — Matched 75-Step On-Policy Continuation Results & Promotion Verdict

**Date:** 2026-12-09  
**Branch / Commit:** `origin/work` (`311cc9a2` launch, `625fb1a0` analysis)  
**Status:** Exploratory matched continuation control completed (`train`, Modal archival, `deploy`/`verify-packed`, Frozen 710 Seed-0, serving bench, and `validation_160_v2`); **multi-seed confirmation and flagship promotion NOT automatically executed.**

---

## 1. Provenance, Clearance & Protocol Disclosures

- **Authorized dataset:** `artifacts/wave_g_curated/g0_dataset_v5` (`dataset_sha256: 9736b24615c6326d8d8d7c9a9ed4708f847548a1cff35bbad193689039b5b57e`, `1,200` training rows, `137` held-out rows).
- **Owner-operated 5-part contamination clearance:** All 5 isolated checks (`MATH-500` `500/500`, `AIME 2024` `30/30`, `AIME 2025` `30/30`, `AIME 2026` `30/30`, isolated `dev_math` `150/150`) passed with `1,200/1,200` kept, `1,746` candidate texts indexed, `0` exclusions, and `0` overlaps across all 5 matching levels.
- **Disclosed protocol & causal-interpretation caveats (exploratory diagnostic control, NOT an airtight pre-registered causal isolation):**
  1. **Earlier student-lineage traces (NOT current-checkpoint on-policy):** `G0 v5` supervises on `shortest_natural_sft` trajectories generated from an *earlier* student-lineage checkpoint (`conv_w4` / pre-Wave-D lineage), NOT fresh rollouts sampled from the current `H3-QAT-4` checkpoint.
  2. **Post-hoc execution decision:** Although `G0 v4` was prespecified prior to observing `G1 v4` outcomes, the decision to execute `G0` at 75 steps followed `G1 v4`'s step-75 failure.
  3. **Composition & replay differences:** `G0 v5` differs from `G1 v4` not only in target provenance, but also in domain composition (math + replay vs math + chemistry + physics + replay) and replay exposure (`v5` single-row decontamination replacement shifted `655 -> 656` replay rows, `543 -> 542` continuation rows).
  4. **First-half supervised-token mismatch:** Exact in-run exposure over steps `1..75` (`seed=42`) was **`626,547` supervised tokens** vs `G1 v4`'s `600,927` (`+4.263%`, bit-exact match to pre-launch simulation).
  5. **Defensible scope of claim:** `G0 v5` vs `G1 v4` supports **empirical superiority of the tested student-lineage continuation recipe over the tested external curated recipe** under the shared 75-step hybrid-QAT setup, NOT definitive single-factor isolation of supervision-distribution shock.

---

## 2. Training Execution & Integrity (`6b18ef886c859043115365b6`)

- **Hardware / Runtime / Cost:** HF `h200`, `1,243s` running (`1,115.0s` script wall, `386.6s` optimizer steps), settled cost **`$1.7264` HF** (cap `$2.50`).
- **Configuration:** Native Halo `DistributedSFTTrainer` + `AdamWBF16`, starting continuous master `c109dac12f1c4f587287b9bad03594c80b38696b317ac5ca134e9e79e139bc34` (`step0_fake_quant_sha256: 441ddfb2...`), fixed asymmetric affine W3 `g=32` gate/up (`3049efa3...`), live symmetric W4 `g=64` attn/down, frozen non-decoder (`1,818` tensors identical to stock), `lr=2e-6`, `warmup=11`, original 150-step cosine schedule stopped cleanly at step 75 (`--stop-at-pause`, `lr_75 = 1.1464e-6`, bit-identical to `G1 v4`).

| Metric | `G1 v4` (Curated Off-Policy, step 75) | `G0 v5` (Matched On-Policy, step 75) |
|---|---:|---:|
| In-run supervised tokens (steps 1–75) | `600,927` | `626,547` (`+4.263%`) |
| Train loss (step 1 -> step 75) | `1.2290 -> 0.4469` | `0.6790 -> 0.2042` |
| Held-out loss (`shortest_natural_sft[test]`, step 0 -> 30 -> 60 -> 75) | `0.3859 -> 0.4206 -> 0.4241 -> 0.4250` (`+0.0391`) | **`0.3859 -> 0.3855 -> 0.3848 -> 0.3842` (`-0.00173`)** |
| In-run screen math (48 items, step 0 -> 75) | `41.67% -> 39.58%` (`-2.08 pp`) | **`41.67% -> 45.83%` (`+4.17 pp`)** |
| In-run screen MCQ (96 items, step 0 -> 75) | `50.00% -> 58.33%` (`+8.33 pp`) | **`50.00% -> 52.08%` (`+2.08 pp`)** |
| In-run screen boxed valid / truncation | `58.33% -> 52.08%` / `33.33% -> 28.47%` | **`58.33% -> 60.42%` / `33.33% -> 31.25%`** |
| Step-75 gate decision | `stop` (held-out loss > step 0) | **`continue`** (all 3 criteria improved) |
| W3 fixed-affine code mobility (`84/84` layers) | `0.1011%` | `0.0824%` (`1,814,531` codes) |
| W4 live code / group mobility (`174/174` layers) | `0.4565%` / — | `0.3696%` (`6,239,435` codes) / `7.745%` (`2,043,099` groups) |
| Non-finite gradients / max grad norm | `0` / finite | `0` / `7.75` |
| Peak reserved training VRAM | — | `91.65 GB` (`85.35 GiB`) |
| Fixed W3 affine buffers (`scales` & `zero_points`) | `84/84` identical | `84/84` identical |

- **Output artifacts & archival:**
  - Continuous master (`decoder_master.safetensors`, `7,780,467,752` B): SHA-256 **`d5f516aa663cbdefa974234f290cead9304fa20e3d2c2a8e71212336fa2b24d1`**.
  - Verified archival to Modal Volume `edgethink-runs:/masters/wave_g_g0_cur1/decoder_master.safetensors` (`27.2s`, `matches_checksums_file: true`, `matches_expected: true`, `~$0.01` Modal; logged in `logs/wave_g_curated/modal_migrate_g0_v5_master.json`), followed by verified deletion of the redundant HF bucket master copy during `deploy`.
  - Fake-quantized training digest (`final_snap_sha256`): **`f06963fd758e671a06b23c92f0878ae1f3ce3064d797a9c9772dd251e443691e`**.

---

## 3. Native Deployment & Export Parity (`6b18f57d126924c4c85255bf`)

- **Hardware / Runtime / Cost:** HF `rtx-pro-6000`, `1,223s` running, settled cost **`$0.9342` HF**.
- **Packed checkpoint (`h3_qat_ple_int4`):**
  - Persisted privately at `johannn05/edgethink-g0-cur1-packed` (`5,946,807,236` B total repo).
  - `model.safetensors`: **`5,914,469,108` B (`5.5083 GiB`)**, SHA-256 **`85c3304d576f11b5abdd83bcb12e5a1e97e6bc7be703a50e9058eae15f8b94ff`**.
  - `verify-packed` `served_decoder_linear_sha256`: **`f06963fd758e671a06b23c92f0878ae1f3ce3064d797a9c9772dd251e443691e`** (`decoder_codes_exact: true`, `max_dequant_abs_diff: 0.0` across all 258 decoder layers; INT4 PLE `g=128`; `HummingLinearKernel` on `gate_up_proj`, `MarlinLinearKernel` on `down_proj`/`qkv_proj`/`o_proj`).
  - Load-reported VRAM: **`5.97 GiB`** (`-9.39 GiB` vs BF16 `15.36 GiB`, identical to `H3-QAT-4`).
  - Serving throughput (`plain` benchmark, 3 repeats): `c=1` **`213.2 tok/s`** (`16.7 ms` TTFT), `c=32` **`2,562.8 tok/s`** (`42.8 ms` TTFT).

---

## 4. Behavioral Evaluation — Frozen 710 Seed-0 & `validation_160_v2`

### A. Frozen 710 Seed-0 Comparison (`logs/wave_g_curated/g0_v5_seed0_comparison.json`)

| Suite / Metric | `H3-QAT-4` (Incumbent) | `G1 v4` (Step 75) | `G0 v5` (Step 75) | `G0 v5 - H3-QAT-4` | `G0 v5 - G1 v4` |
|---|---:|---:|---:|---:|---:|
| `dev_math` strict (`n=150`) | `56.67%` (`85/150`) | `42.67%` (`64/150`) | **`54.67%` (`82/150`)** | `-2.00 pp` (`p=0.690`) | **`+12.00 pp` (`p=0.0079`)** |
| `dev_math` relaxed (`n=150`) | `57.33%` (`86/150`) | `43.33%` (`65/150`) | **`54.67%` (`82/150`)** | `-2.67 pp` (`p=0.557`) | **`+11.33 pp` (`p=0.0115`)** |
| `dev_math` valid boxed format | `90.67%` | `88.67%` | **`92.00%`** | `+1.33 pp` | `+3.33 pp` |
| `dev_math` mean tokens / strict TPC | `3,647.0` / `6,435.9` | `3,382.2` / `7,927.1` | `3,628.5` / `6,637.6` | `-18.5` / `+201.6` | `+246.3` / `-1,289.6` |
| `dev_math` truncation / unclosed thought | `8.00%` (`12`) / `6` | `4.67%` (`7`) / `6` | `8.00%` (`12`) / `6` | `0` / `0` | `+3.33 pp` / `0` |
| `MMLU-Pro` non-math (`n=240`) | `62.50%` (`150/240`) | `58.33%` (`140/240`) | **`62.50%` (`150/240`)** | `0.00 pp` (`0`) | **`+4.17 pp` (`+10`)** |
| `IFEval` overall (`n=160`) | `81.88%` (`131/160`) | `79.38%` (`127/160`) | `79.38%` (`127/160`) | `-2.50 pp` (`-4`) | `0.00 pp` (`0`) |
| `BFCL` tool-use (`n=160`) | `88.75%` (`142/160`) | `88.75%` (`142/160`) | `88.13%` (`141/160`) | `-0.63 pp` (`-1`) | `-0.63 pp` (`-1`) |

### B. Independent `validation_160_v2` (`6b18fb86126924c4c8525a26`, `326s`, `$0.2490` HF)

| Stratum / Domain | `H3-QAT-4` (Incumbent) | `G0 v5` (Step 75) | Paired Delta (Rescues / Regressions) | 95% Bootstrap CI / McNemar `p` |
|---|---:|---:|---:|---:|
| **Overall (`n=160`)** | `73/160` (`45.63%`) | **`80/160` (`50.00%`)** | **`+7` (`+4.38 pp`; `16` vs `9`)** | `[-1.88, +10.62 pp]` / `p=0.2295` |
| **Math (`n=80`)** | `24/80` (`30.00%`) | **`29/80` (`36.25%`)** | **`+5` (`+6.25 pp`; `8` vs `3`)** | `[-1.25, +13.75 pp]` / `p=0.2266` |
| **Quantitative STEM (`n=80`)** | `49/80` (`61.25%`) | **`51/80` (`63.75%`)** | **`+2` (`+2.50 pp`; `8` vs `6`)** | `[-6.25, +12.50 pp]` / `p=0.7905` |
| — Chemistry (`41`) / Physics (`35`) / Eng (`4`) | `21` / `25` / `3` | `23` / `24` / `4` | `+2` / `-1` / `+1` | — |
| Mean tokens / Truncations / Failures | `2,969.4` / `30` / `0` | `2,923.1` / `30` / `0` | `-46.3` (`-1.56%`) / `0` / `0` | — |

---

## 5. Prespecified Promotion-Gate Scorecard (`docs/WAVE_G_G0_75STEP_PROTOCOL.md` §5)

| Prespecified Gate | Requirement | Observed `G0 v5` | Verdict |
|---|---|---|---|
| 1a. Frozen 710 `dev_math` strict floor | `>= 54.67%` (`82/150`) | `54.67%` (`82/150`) | **PASS** (exact floor) |
| 1b. Frozen 710 `MMLU-Pro` floor | `>= 60.50%` | `62.50%` (`150/240`) | **PASS** (`+2.00 pp`) |
| 1c. Frozen 710 `IFEval` floor | `>= 78.00%` | `79.38%` (`127/160`) | **PASS** (`+1.38 pp`) |
| 1d. Frozen 710 `BFCL` floor | `>= 87.00%` | `88.13%` (`141/160`) | **PASS** (`+1.13 pp`) |
| 2a. `validation_160_v2` transfer gate | `>= 76/160` (`+3`), no stratum drop `> 2` | **`80/160` (`+7`; math `+5`, STEM `+2`)** | **PASS** |
| 3a. Held-out loss & gradient health | Step-75 loss `<= 0.3859`, `0` non-finite | `0.3842`, `0` non-finite | **PASS** |
| 3b. Native export & footprint integrity | Exact `verify-packed` SHA parity, unchanged size | Exact `f06963fd...`, `5.508 GiB`, `5.97 GiB` VRAM | **PASS** |

### Scientific Verdict & Confirmation Recommendation

- **Recipe comparison finding (properly scoped):** Under identical starting master, fixed W3 grid, live W4 policy, optimizer, and 150-step cosine schedule through step 75, the tested **earlier student-lineage continuation recipe (`G0 v5`)** avoided `G1 v4`'s severe regression, outperforming `G1 v4` by **`+12.00 pp` (`p=0.0079`)** on strict `dev_math`, **`+4.17 pp`** on `MMLU-Pro`, and `-0.0408` nats on held-out loss. Because `G0 v5` uses earlier student-lineage traces (not current-checkpoint on-policy rollouts), differs in domain composition (math-only vs math+chem+phys) and replay rows (`v5`), carries a `+4.263%` token mismatch, and was launched post-hoc, this establishes superiority of the tested student-lineage continuation recipe over the tested external curated recipe — NOT definitive single-factor isolation of supervision-distribution shock.
- **Promotion-entry verdict:** **PASS — ELIGIBLE FOR SEPARATELY AUTHORIZED MULTI-SEED CONFIRMATION (DO NOT PROMOTE ON SINGLE SEED).** While `G0 v5` cleared every prespecified screening gate (notably `+7/160` on independent `validation_160_v2`), the single-seed `validation_160_v2` gain is not statistically significant on its own (`p=0.2295`, 95% CI `[-1.88, +10.62 pp]`) and Seed-0 `dev_math` (`-2.00 pp`, `p=0.69`) / `IFEval` (`-2.50 pp`) sit slightly below `H3-QAT-4`.
- **Separately costed confirmation option (NOT launched):**
  - Run Frozen 710 **seeds 1 & 2** on `johannn05/edgethink-g0-cur1-packed` (`rtx-pro-6000`, `22m` timeout = `$1.01` worst-case, **`~$0.62`** expected HF) + optional second seed of `validation_160_v2` (`10m` = `$0.46` worst-case, **`~$0.25`** expected HF) -> total **`$0.87` expected / `$1.47` HF hard cap**.
  - **Wednesday freeze recommendation:** Keep **`H3-QAT-4`** as the immutable default flagship unless the owner explicitly authorizes this `$1.47` multi-seed confirmation before Wednesday evening freeze AND `G0 v5`'s 3-seed mean outperforms or matches `H3-QAT-4` across all four suites without losing `dev_math` or `IFEval`.

---

## 6. Completed Multi-Seed Confirmation Results & Locked Verdict (2026-12-09)

Executed strictly under the pre-committed locked protocol (`docs/G0_V5_CONFIRMATION_PROTOCOL.md`, commit `750a5603`) prior to observing any confirmation outcome:
- **Jobs:** `6b194f7f126924c4c852af2d` (batched `G0 v5` Frozen 710 seeds 1 & 2 + `val160_v2` seed 1 in ONE unmodified vLLM session, `726s`, `$0.5546` HF) + `6b194f7d126924c4c852af2b` (matched `H3-QAT-4` `val160_v2` seed 1, `331s`, `$0.2528` HF) -> **total `$0.8074` HF (`46.1%` of `$1.75` cap; `0` failed requests, `0` empty completions, `0` prompt mismatches)**.
- **Full JSON artifact:** `logs/wave_g_curated/g0_v5_confirm_summary.json`.

### A. Matched 3-Seed Frozen 710 (`n = 3` inference seeds; problem-clustered 95% CIs & randomization `p`)

| Suite (`Problems × Seeds`) | `G0 v5` Per-Seed (`S0 / S1 / S2`) | `G0 v5` Mean | `H3-QAT-4` Per-Seed (`S0 / S1 / S2`) | `H3-QAT-4` Mean | `G0 - H3` (Cluster 95% CI, `p`) |
|---|---|---:|---|---:|---|
| `dev_math` strict (`150 × 3`) | `54.67 / 57.33 / 58.67%` | **`56.89%`** | `56.67 / 56.67 / 56.00%` | `56.44%` | `+0.44 pp [-3.11, +3.78]`, `p=0.897` |
| `dev_math` relaxed (`150 × 3`) | `54.67 / 57.33 / 58.67%` | **`56.89%`** | `57.33 / 56.67 / 56.00%` | `56.67%` | `+0.22 pp [-3.33, +3.78]`, `p=1.000` |
| `MMLU-Pro` non-math (`240 × 3`) | `62.50 / 62.50 / 64.58%` | `63.19%` | `62.50 / 67.92 / 63.33%` | **`64.58%`** | `-1.39 pp [-4.31, +1.53]`, `p=0.410` |
| — `MMLU-Pro` STEM (`112 × 3`) | `64.29 / 65.18 / 70.54%` | **`66.67%`** | `62.50 / 69.64 / 66.96%` | `66.37%` | `+0.30 pp [-4.17, +4.76]`, `p=1.000` |
| `IFEval` (`160 × 3`) | `79.38 / 81.25 / 83.75%` | `81.46%` | `81.88 / 83.75 / 83.75%` | **`83.12%`** | `-1.67 pp [-5.00, +1.67]`, `p=0.398` |
| `BFCL` tool-use (`160 × 3`) | `88.12 / 86.88 / 88.75%` | `87.92%` | `88.75 / 88.75 / 88.75%` | **`88.75%`** | `-0.83 pp [-2.71, +0.83]`, `p=0.485` |
| `dev_math` mean tok / rel. TPC / trunc | `3,578.3` / **`6,289.9`** / **`6.67%`** | — | `3,676.0` / `6,487.1` / `8.89%` | — | `-2.7%` tok / `-3.0%` TPC / `-2.22 pp` trunc |

### B. Matched 2-Seed Independent `validation_160_v2` (`160 × 2 = 320` evals)

| Stratum | `G0 v5` (`S0 / S1` -> Pooled) | `H3-QAT-4` (`S0 / S1` -> Pooled) | `G0 - H3` Per-Seed (`S0 / S1`) | Pooled Diff (Cluster 95% CI, `p`) |
|---|---|---|---|---|
| **Overall (`160 × 2`)** | `50.00 / 48.12%` -> **`49.06%` (`157/320`)** | `45.62 / 46.88%` -> `46.25%` (`148/320`) | `+4.38 pp / +1.25 pp` | **`+2.81 pp [-0.94, +6.56]`**, `p=0.2148` |
| Math (`80 × 2`) | `36.25 / 32.50%` -> `34.38%` (`55/160`) | `30.00 / 31.25%` -> `30.63%` (`49/160`) | `+6.25 pp / +1.25 pp` | `+3.75 pp [-1.25, +9.38]`, `p=0.2709` |
| STEM (`80 × 2`) | `63.75 / 63.75%` -> `63.75%` (`102/160`) | `61.25 / 62.50%` -> `61.88%` (`99/160`) | `+2.50 pp / +1.25 pp` | `+1.87 pp [-3.75, +7.50]`, `p=0.6607` |

### C. Locked Gate Outcome & Flagship Freeze Recommendation
- **Gate A (Retention Floors):** **PASS** (`8/8`).
- **Gate B (Efficiency & Integrity):** **PASS** (`2/2`).
- **Gate C (Consistent Practical Capability Advantage):** **FAIL (`4/5`)** — failed `val160_statistically_non_inconclusive` (clustered 95% CI `[-0.94, +6.56 pp]` crosses `0`, `p=0.2148`; fallback `val160 >= +3.00 pp` AND `dev_math` relaxed `>= +1.00 pp` also not met at `+2.81 pp` / `+0.22 pp`).
- **Locked Recommendation:** **`RETAIN_H3_QAT_4_FLAGSHIP`**. Note: non-significant differences are NOT proof of equivalence, and 3 inference seeds do NOT constitute independent training-seed replication. Given the inconclusive `val160_v2` margin (shrinking from `+4.38 pp` on Seed 0 to `+1.25 pp` on Seed 1), mild directional general-retention softness (`IFEval -1.67 pp`, `MMLU-Pro -1.39 pp`, `BFCL -0.83 pp`), and `H3-QAT-4`'s existing B200 verification and simpler single-stage QAT lineage, **`H3-QAT-4` (`83f8829e...`) is the recommended Wednesday evening freeze flagship**.

