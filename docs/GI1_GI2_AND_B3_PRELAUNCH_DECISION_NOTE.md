# Pre-Final-300 Freeze Verification, GI-1 Denominator Reconciliation, GI-2 (`210` vs `280`) & Live-Conditional Decision Table

**Date:** 2026-12-10 (`$0.00` CPU-only preparation across all providers)  
**Pinned Stack:** Halo `1.3.0` (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`), immutable `H3-QAT-4` (`83f8829e...`), private `origin/work`, `final_review: false`.  
**Freeze Manifest:** `configs/edgethink/plan_b_final300_freeze_manifest.json` (committed and pushed strictly BEFORE receiving owner seed or `Final-300` inference items).

---

## 1. `GI-1` Denominator Reconciliation & Preserved Negative Result (`logs/gi1/gi1_denominator_audit.json`)

Correcting the earlier shorthand in `docs/RUN_LOG.md` that listed `+11.7 pp` alongside `66.67%–67.08%` without separating the two distinct denominators on archived 3-seed `MMLU-Pro-240` (`H3-QAT-4`, `n = 240`, `720` archived traces, no archived logprobs):

| Metric (`H3-QAT-4`, `MMLU-Pro-240`) | Value | Denominator / Exact Definition |
|---|---:|---|
| 3-Seed Standalone Mean | **`64.58%`** (`155.0/240`; seeds `150, 163, 152`) | Mean across all `720` traces (`465/720`) |
| Oracle `pass@3` | **`78.75%`** (`189/240`) | At least 1 of 3 seeds correct |
| **Total `pass@3` Headroom over 3-Seed Standalone** | **`+14.17 pp`** (`+34.0/240`) | `78.75% − 64.58%` (NOT `+11.67 pp`!) |
| `K=3` Majority (`majority_shortest`, exact `num_tokens`) | **`67.08%`** (`161/240`, `+2.50 pp`) | Captures `17.6%` of total headroom; recovers `161/189 = 85.19%` of oracle-correct items |
| **Remaining Selector Headroom above `67.08%` `K=3` Majority** | **`+11.67 pp`** (`28/240`) | `78.75% − 67.08%` (`+12.08 pp` = `29/240` above `66.67%` Seed-0 earliest-tiebreak `160/240`; `+11.81 pp` above `66.94%` 3-rotation mean) |

- **Preserved Negative Result (Pure Length Escalation on `H3-QAT-4`):** Although traces `>= 1,500` tokens fail `-17.05 pp` more often (`53.90%` vs `70.95%` for `< 1,500` tok across all `720` traces) so pure length escalation beats **K-matched** random (`+2.50` to `+3.05` items for `tau ∈ {1500, 2000, 2500, 3000}`), escalating long traces spends ~`2×` more tokens per escalated item than escalating random items. Under an **equal total token budget** (3 starting-seed rotations, 500-seed token-matched random replay):
  - `tau=1500`: `160.00/240 (66.67%)` vs Tok-Rand `159.13` (`+0.87`, `0/3` rotations `> p95`)
  - `tau=2000`: `159.33/240 (66.39%)` vs Tok-Rand `158.51` (`+0.82`, `0/3` rotations `> p95`)
  - `tau=2500`: `158.67/240 (66.11%)` vs Tok-Rand `158.00` (`+0.67`, `0/3` rotations `> p95`)
  - `tau=3000`: `159.00/240 (66.25%)` vs Tok-Rand `157.64` (`+1.36`, `0/3` rotations `> p95`)
  - **Conclusion:** Pure length/truncation escalation does **NOT** beat token-matched random on `H3-QAT-4` without live logprobs.

---

## 2. `GI-2` (`210` vs `280`) + Live-Conditional Confirmation Decision Table (**NOT Launched / NOT Authorized**)

- **Verified Gold Isolation (`..\edgethink_gi2_holdout\`):** `gi2_mmlu_pro_280_owner_gold.jsonl` remains strictly outside git (SHA-256 `b038a8f9...` verified without reading gold rows); `gi2_mmlu_pro_280_inference_blind.jsonl` (SHA-256 `faee621d...`) verified `280/280` rows (`20 × 14` disciplines), `0` forbidden keys. A deterministic `210`-item (`15/discipline × 14`) nested slice requires zero regeneration.
- **Upstream Pretraining Exposure Caveat:** `0` overlap against our `5,807` project dev/train rows confirms zero project-level leakage, **but does NOT exclude upstream `google/gemma-4-E4B-it` pretraining exposure to public `TIGER-Lab/MMLU-Pro` items**.

| Option (All `rtx-pro-6000` `$2.75/hr`, Live Logprobs, `$0` Sandbox) | Scope | Models | Exp Time / HF USD | Cap Time / HF USD | Matched-Budget Random Control | Tradeoff / Verdict |
|---|---|---|---:|---:|---|---|
| **GI-2 `210` Full `K=3` (Missing Option Costed)** | `210` (`15/subj × 14`) | `3` (`H3`, `G-W4`, `BF16`) | `44.3m` / **`$2.03`** | `67m` / **`$3.07`** | **Exact 500-seed K- & token-matched null `[p05, p95]`** | Best 3-model statistical control per dollar (`h3 $0.60/$0.92`, `g-w4 $0.64/$0.96`, `bf16 $0.80/$1.19`) |
| **GI-2 `280` Option A (Bare Live Conditional)** | `280` (`20/subj × 14`) | `3` (mean `K≈1.45`) | `32.7m` / **`$1.50`** | `47m` / **`$2.15`** | **NONE** (`~70%` items lack `c1/c2`) | True live wall clock, but **cannot** evaluate matched-budget random! |
| **GI-2 `280` Option A-1 (Live Cond. + 1-Seed / HT Random)** | `280` (`20/subj × 14`) | `3` (union `K≈1.77`) | `37.4m` / **`$1.71`** | `57m` / **`$2.61`** | 1-seed live random OR 30% Horvitz-Thompson subsample (reusing `c0`) | Unbiased mean via HT or 1-seed draw, but noisy (`±2–3` items; no `p95` band) |
| **GI-2 `280` Option A-2 (Live Cond. + 5-Seed Random)** | `280` (`20/subj × 14`) | `3` (union `K≈2.32`) | `45.3m` / **`$2.08`** | `67m` / **`$3.07`** | Only 5 random seeds (reusing `c0`) | **Dominated by `210` Full `K=3` (`$2.03/$3.07`)** which gives 500 seeds! |
| **GI-2 `280` Option B (2-Model Full `K=3`)** | `280` (`20/subj × 14`) | `2` (`H3`, `G-W4`) | `33.3m` / **`$1.53`** | `49m` / **`$2.25`** | **Exact 500-seed K- & token-matched null `[p05, p95]`** | Fits `<= $2.50` cap with full 500-seed random control; omits `BF16` |
| **GI-2 `280` Option C (3-Model Full `K=3`)** | `280` (`20/subj × 14`) | `3` (`H3`, `G-W4`, `BF16`) | `55.2m` / **`$2.53`** | `81m` / **`$3.72`** | **Exact 500-seed K- & token-matched null `[p05, p95]`** | Gold standard; check post-B2/B3 surplus first |
| **Live Conditional Deployment Confirmation (Post-B3)** | `120–300` `Final-300` | `2` (`H3`, `BF16`) | `~27m` / **`~$1.25`** | `~40m` / **`~$1.85`** | Separates real conditional GPU wall-clock savings from `B3` shared-`K=5` pool replay | **NOT authorized**; decide strictly after `B2` + `B3` settle! |

### How Matched-Budget Random Controls Work Under Live-Conditional Option A
Under bare Option A (`p_esc ≈ 0.30`, mean `K = 1.45`), non-escalated items (`~70%`) have only `c0`. To obtain valid matched-budget random controls without bias:
1. **Dedicated 1-Seed Live Random Arm (Option A-1):** Reuse `c0` across all 280 items, draw one pre-registered random ordering, and generate `c1/c2` ONLY for randomly escalated items not already escalated by adaptive (`union = 2p - p² = 0.51`, `mean K = 1.77`, `+$0.21` exp / `+$0.46` cap). Limitation: single-draw Monte Carlo noise (`±2–3` items).
2. **Horvitz-Thompson Stratified Subsample (Option A-1b):** Generate `c1/c2` for a random `q = 30%` of the non-escalated items (`union = 0.51`, same `$1.71 / $2.61` cost) to estimate the exact population random-escalation mean and analytical SE unbiasedly.
3. **Multi-Seed Union Collapse (Option A-2):** Even 5 independent random seeds push the union escalated fraction to `1 - (1 - 0.30)^6 = 88.2%` (`mean K = 2.32`, `$2.08` exp / `$3.07` cap), matching the exact cap of `210`-question full `K=3` (`$2.03 / $3.07`) while still lacking 500-seed `[p05, p95]` resolution.

---

## 3. Cumulative `B3` Caps, Sandbox Spend Reconciliation & Behavioral Audit Safeguard

- **Cumulative `Revised B3` Enforcement (`plan_b_bundles.py`):**
  - HF GPU cap: `$1.56` (`h3_qat_4`, `34m`) + `$1.74` (`google_w4_qat`, `38m`) + `$2.20` (`stock_bf16`, `48m`) = **`$5.50` cumulative** across all 3 jobs.
  - Baseten Sandbox cap: `$0.08 + $0.08 + $0.08 =` **`$0.24 <= $0.25` cumulative** across all 3 jobs (fixed from prior `$0.12 × 3 = $0.36`).
  - Identical no-critique aliasing in `plan_b_campaign.py::run_b3_model_suite` mirrors `deep_core` / `deep_verified` from `deep_core_no_critique` / `deep_verified_no_critique` when `policy.enable_self_critique=False`, eliminating `~1,043` redundant identical sandbox calls (`~4.7m` GPU wall time) per model (`~14m` saved across B3) with zero change to verifier logic or outputs.
- **Exact Baseten Sandbox Spend Reconciliation from `B1-R`:**
  - `B1-R` actual: `$0.00901` across `3` models × `36` items (`22` reasoning, `16/22` covered), `706` calls, `374.37s` wall (`$0.000250/item`, `$0.00001276/call`).
  - `Final-300` disposable-seed coverage: `214/240` reasoning items (`89.2%`, `16/18` families; `fin_capped_stars_bars` & `fin_diamond_lattice_count` unverifiable).
  - Projected `B3` sandbox calls (aliased): `~4,695` across 3 models -> **`$0.036` (wall-rate 1 GiB) to `$0.060` (call-rate 1 GiB) to `$0.075` (item-rate `300/36`)**, and even under a conservative `8 GiB` billing ceiling **`$0.097`** — strictly well inside the **`$0.25` cumulative cap**.
- **Baseten Behavioral Audit Scaling Safeguard (`docs/MECHANISTIC_AUDIT_PILOT_200_REPORT.md`):** Do **NOT** automatically scale solely because aggregate human `kappa > 0.75`; scaling requires verifying aggregate kappa, **class-specific reliability, annotation quality, and privacy compliance**, plus explicit owner authorization.
