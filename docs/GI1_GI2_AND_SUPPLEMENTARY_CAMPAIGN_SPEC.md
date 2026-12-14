# EdgeThink — Corrected GI-1 Report, GI-2 Design (`210/280/420/700`), Live Conditional Confirmation & Expanded `$30` Supplementary Research Campaign

> **Date:** 2026-12-10 (`$0.00` CPU-only preparation; **NO supplementary GPU or Baseten Model API jobs launched or authorized yet**)  
> **Reconciled Funding Basis:** Owner-confirmed live HF dashboard balance **`$59.59`** minus strictly untouched **`$20.00` protected HF reserve** = **`$39.59`** nominal non-personal HF research funds (`$38.29` conservative after possible `B1-R` `$1.3047` lag; `$32.64` worst-case if all Dec 10 `$6.95` lagged; zero double-counting of the earlier `$12.43` release). After authorized `B2` (`$2.19` exp / `$2.90` cap) + `Revised B3` (`$3.56` exp / `$5.50` cap) = `$5.75` exp / `$8.40` cap, post-B2/B3 available non-personal HF funding is **`$31.19` (at full caps) to `$33.84` (at expected spend)**.  
> **Storage Constraint (CRITICAL):** Additional HF compute credits do **NOT** expand HF storage. Live verified HF storage (`2026-12-10T22:39Z`): private bucket **`69.3834 GB`** (`< 82.5 GB`) + HF repos **`23.8107 GB`** = **`93.1941 GB < 95.0 GB`** (**`1.8059 GB` total headroom**). Zero unapproved artifact deletions; zero new `~6 GB` weight copies uploaded to HF.

---

## 1. Workstream D (Part 1) — Complete Corrected `GI-1` General-Intelligence Report (`$0.00` CPU)

**Source & Epistemic Provenance:** `OFFLINE_SIMULATION_REPLAY_FROM_ARCHIVED_3SEED_COMPLETIONS` across 6 models × `240` `MMLU-Pro` non-math items (`13` subjects; `math` excluded) × `3` inference seeds = `4,320` traces (`logs/gi1/gi1_comprehensive_audit.json`, `logs/gi1/gi1_denominator_audit.json`; **no token logprobs exist in archived traces** — archived structure/length heuristics are NEVER described as token-logprob confidence).

### 1.1 Exact Headroom Denominators (`H3-QAT-4`, `n = 240`, `720` Traces)
| Metric | Value | Exact Definition |
|---|---:|---|
| 3-Seed Standalone Mean | **`64.58%`** (`155.0/240`; seeds `62.50 / 67.92 / 63.33%`) | Mean accuracy across all `720` traces (`465/720`) |
| Oracle `pass@3` | **`78.75%`** (`189/240`) | Correct on at least 1 of 3 seeds |
| **Total Oracle Headroom above 3-Seed Standalone** | **`+14.17 pp`** (`+34.0/240`) | `78.75% − 64.58%` |
| `K=3` Majority (`majority_shortest`, exact `num_tokens`) | **`67.08%`** (`161/240`, `+2.50 pp`) | Captures `17.65%` of total headroom; recovers `161/189 = 85.19%` of oracle-correct items |
| **Remaining Selector Headroom above `K=3` Majority** | **`+11.67 pp`** (`28/240`) | `78.75% − 67.08%` (`+12.08 pp` = `29/240` above `66.67%` Seed-0 earliest tiebreak; `+11.81 pp` above `66.94%` 3-rotation mean) |

### 1.2 Preserved Negative Finding: Pure-Length Escalation Fails Token-Matched Random on `H3-QAT-4`
- Traces `>= 1,500` tokens fail `-17.05 pp` more often (`53.90%` `145/269` vs `70.95%` `320/451` for `< 1,500` tok), so pure-length escalation beats **K-matched** random (`+2.50` to `+3.05` items across `tau ∈ {1500, 2000, 2500, 3000}`).
- However, escalating long traces consumes ~`2×` more tokens per escalated item than escalating random items. Under an **equal total token budget** (3 starting-seed rotations × 500-seed token-matched random replay): `tau=1500` `+0.87` (`0/3 > p95`), `tau=2000` `+0.82` (`0/3 > p95`), `tau=2500` `+0.67` (`0/3 > p95`), `tau=3000` `+1.36` (`0/3 > p95`).
- **Conclusion:** Pure length/truncation escalation does **not** reliably outperform token-matched random on `H3-QAT-4` without live token logprobs.

### 1.3 Quantitative STEM vs. Remaining Subjects vs. Factual / Non-STEM Decomposition (10,000-Draw Prompt-Cluster 95% CIs)
| Subject Group (`n`) | `H3-QAT-4` 3s (95% CI) | `Stock BF16` 3s (95% CI) | `Google W4 QAT` 3s | `Trained W4-4` 3s | Paired `H3 − BF16` (95% CI) | `H3` `pass@3` / `MajS` |
|---|---:|---:|---:|---:|---:|---|
| **All 13 Subjects (`n=240`)** | `64.58% [59.44, 69.72]` | `69.31% [64.17, 74.31]` | `65.42%` | `64.31%` | **`-4.72 pp [-8.06, -1.39]`** | `78.75% / 67.08%` |
| **Quantitative STEM — 5 Subj (`n=94`)** *(chem, CS, econ, eng, phys)* | `66.31% [58.51, 73.76]` | `77.30% [70.21, 84.04]` | `73.40%` | `69.15%` | **`-10.99 pp [-16.67, -5.32]`** | `82.98% / 68.09%` |
| **Remaining 2 Subjects (`n=38`)** *(biology 19, business 19)* | `77.19% [65.79, 87.72]` | `77.19% [65.79, 87.72]` | `78.95%` | `74.56%` | **`+0.00 pp [-5.26, +5.26]`** | `89.47% / 81.58%` |
| **Broader STEM — 7 Subj (`n=132`)** *(Quant 5 + bio + bus)* | `69.44%` | `77.27%` | `75.00%` | `70.71%` | **`-7.83 pp [-12.37, -3.28]`** | `84.85% / 71.97%` |
| **Factual / Non-STEM — 6 Subj (`n=108`)** *(health, hist, law, other, phil, psych)* | `58.64% [50.31, 66.67]` | `59.57% [51.23, 67.90]` | `53.70%` | `56.48%` | **`-0.93 pp [-5.86, +3.70]`** | `71.30% / 60.19%` |

- **Key Diagnostic Interaction:** The `(H3-QAT-4 − Stock BF16)` gap is **`-10.07 pp [-17.55, -2.68]`** steeper on Quantitative STEM (`-10.99 pp`) than on Factual/Non-STEM (`-0.93 pp`). Notably, `Google Official W4 QAT` exhibits the **opposite** pattern (`-3.90 pp [-10.28, +2.13]` NS on Quant STEM vs **`-5.86 pp [-11.11, -0.93]`** on Factual/Non-STEM, where `H3` leads `Google W4` by `+4.94 pp [-0.93, +10.80]`), while `Trained W4-4` (`-8.16 pp` Quant STEM, `-5.00 pp` overall) mirrors `H3-QAT-4`.
- **Non-Erasure Caveat:** Failed offline recovery on unrecovered items does **NOT** prove permanent knowledge erasure (it reflects decoding/selection limitations under `K=3` without live logprobs and truncated derivations).

### 1.4 Complete 13-Subject Coverage (Strictly Exploratory, `n = 18–19`/Subject)
| Subject (`n`) | Group | `H3-QAT-4` (3s / p@3 / MajS) | `Stock BF16` (3s / p@3 / MajS) | `Google W4` (3s / p@3 / MajS) | `W4-4` (3s / p@3 / MajS) | `H3 − BF16` (95% CI) |
|---|---|---:|---:|---:|---:|---|
| `biology` (19) | Rem-2 | `73.68 / 84.21 / 78.95` | `71.93 / 89.47 / 84.21` | `77.19 / 84.21 / 78.95` | `70.18 / 73.68 / 73.68` | `+1.75 [-7.02, +10.53]` |
| `business` (19) | Rem-2 | `80.70 / 94.74 / 84.21` | `82.46 / 89.47 / 84.21` | `80.70 / 94.74 / 84.21` | `78.95 / 84.21 / 84.21` | `-1.75 [-7.02, +3.51]` |
| `chemistry` (19) | Quant-5 | `63.16 / 78.95 / 63.16` | `80.70 / 89.47 / 89.47` | `66.67 / 73.68 / 73.68` | `70.18 / 84.21 / 84.21` | `-17.54 [-29.82, -5.26]` |
| `computer science` (19) | Quant-5 | `71.93 / 94.74 / 73.68` | `73.68 / 89.47 / 84.21` | `71.93 / 84.21 / 73.68` | `75.44 / 89.47 / 84.21` | `-1.75 [-12.28, +8.77]` |
| `economics` (19) | Quant-5 | `70.18 / 84.21 / 68.42` | `80.70 / 94.74 / 89.47` | `85.96 / 94.74 / 89.47` | `71.93 / 84.21 / 73.68` | `-10.53 [-26.32, +3.51]` |
| `engineering` (19) | Quant-5 | `57.89 / 68.42 / 57.89` | `71.93 / 84.21 / 73.68` | `59.65 / 68.42 / 57.89` | `59.65 / 73.68 / 73.68` | `-14.04 [-28.07, -1.75]` |
| `physics` (18) | Quant-5 | `68.52 / 88.89 / 77.78` | `79.63 / 94.44 / 77.78` | `83.33 / 94.44 / 88.89` | `68.52 / 88.89 / 77.78` | `-11.11 [-22.22, +0.00]` |
| `health` (18) | Fact-6 | `62.96 / 72.22 / 66.67` | `59.26 / 61.11 / 61.11` | `57.41 / 66.67 / 55.56` | `59.26 / 66.67 / 61.11` | `+3.70 [-3.70, +12.96]` |
| `history` (18) | Fact-6 | `40.74 / 50.00 / 38.89` | `50.00 / 55.56 / 50.00` | `50.00 / 66.67 / 50.00` | `46.30 / 61.11 / 50.00` | `-9.26 [-24.07, +1.85]` |
| `law` (18) | Fact-6 | `42.59 / 66.67 / 44.44` | `48.15 / 61.11 / 50.00` | `33.33 / 61.11 / 27.78` | `42.59 / 50.00 / 50.00` | `-5.56 [-18.52, +9.26]` |
| `other` (18) | Fact-6 | `61.11 / 72.22 / 55.56` | `59.26 / 77.78 / 61.11` | `44.44 / 72.22 / 33.33` | `55.56 / 66.67 / 55.56` | `+1.85 [-12.96, +16.67]` |
| `philosophy` (18) | Fact-6 | `64.81 / 83.33 / 72.22` | `64.81 / 77.78 / 66.67` | `66.67 / 77.78 / 61.11` | `59.26 / 77.78 / 66.67` | `+0.00 [-7.41, +7.41]` |
| `psychology` (18) | Fact-6 | `79.63 / 83.33 / 83.33` | `75.93 / 77.78 / 77.78` | `70.37 / 77.78 / 72.22` | `75.93 / 83.33 / 77.78` | `+3.70 [-3.70, +12.96]` |

### 1.5 Training-Exposure Evidence & Limitations + Non-STEM Structural Audit (`IFEval` / `BFCL`)
- **`shortest_natural_sft` (`4,612` rows) Exposure:** `math 30.8%`, `tool_calling 31.0%`, `IF 20.6%`, `general_qa 17.6%`; `0` MMLU-Pro training rows; incidental non-math keyword matches `CS 5.3%`, `physics 3.8%`, `history 2.7%`, `business 2.6%`, all other subjects `<= 1.1%`.
- **Limitations:** Zero overlap against `5,807` local project dev/train rows does **NOT** exclude unknown upstream `google/gemma-4-E4B-it` pretraining exposure to public MMLU-Pro; per-row step draws (`350` Stage-1 + `250` Stage-2) cover subsets of the `4,612`-row pool.
- **IFEval & BFCL (`n=160 × 3`):** On IFEval, `100%` of Seed-0 failures are blindly flaggable with `0` FP across all 4 models (`H3`: `29/29` flagged, `14/29` recoverable at `pass@3 = 90.63%`). On BFCL, `H3-QAT-4` (`88.75%`) and `W4-4` (`88.96%`) have **`0/18` (`0%`)** syntax/schema failures vs `9/26` on `Stock BF16` and `8/28` on `Google W4 QAT`.

---

## 2. Workstream D (Part 2) — Expanded `GI-2` Costing (`210 / 280 / 420 / 700`) & Live Logprob Specification (**NOT Launched**)

### 2.1 Pool Feasibility, Gold Isolation & Upstream Caveat
- **Pinned Source:** `TIGER-Lab/MMLU-Pro@b189ec765aa7ed75c8acfea42df31fdae71f97be` (`parquet_sha256: 0e24a191...`, `12,032` test rows -> `5,807` project dev/train rows scanned, `0` overlaps -> **`11,275` eligible rows** across all `14` disciplines; smallest discipline is `history` with `352` eligible rows).
- **Nested Deterministic Slices:** `210` (`15/disc`) is a prespecified deterministic nested slice of the existing owner-isolated `280`-item pool (`..\edgethink_gi2_holdout\gi2_mmlu_pro_280_inference_blind.jsonl`, SHA `faee621d...`, gold `b038a8f9...` strictly outside git). Extending to `420` (`30/disc`) or `700` (`50/disc`) uses the exact same deterministic salted shuffle (`seed=20261210280`), nesting `210 ⊂ 280 ⊂ 420 ⊂ 700` with zero outcome-based item selection!
- **Pretraining Caveat:** Zero project dev/train overlap does **NOT** protect against unknown upstream `google/gemma-4-E4B-it` pretraining exposure.

### 2.2 Exact Confidence Extraction, Option-Label Tokenization & Calibration Spec (Closes Audit Gaps!)
Auditing `edgethink_live_runner.py` revealed that `LiveVLLMCompletionBackend` currently requests `logprobs=1` and drops `tokens`/`top_logprobs`/`text_offset`, and does not parse `domain="mmlu_pro"`. Therefore `GI-2` will use a dedicated new runner (`scripts/edgethink/gi2_mmlu_pro_runner.py`, zero edits to frozen Final-300 files):
1. **vLLM Request:** Native `/v1/completions` with `logprobs=20` (within vLLM 0.32.0 default `max_logprobs=20`), `temperature=1.0, top_p=0.95, top_k=64, max_tokens=6144`, `seeds=[0, 1009, 2018]`.
2. **Answer Parsing:** Exact frozen `evaluation/general_retention.py::split_thinking_response(..., thinking=True)` + `extract_option_letter(answer_text, n_options)` (`A..J` bounded by `n_options`).
3. **Option-Label Tokenization & Probability Extraction:**
   - Locate exact character span of the extracted option letter `X` inside the post-`<channel|>` `"The answer is (X)"` match using `logprobs.text_offset` (verified on live vLLM 0.32.0 whether `text_offset` starts at `len(prompt)` or `0` during a 2-item in-job canary).
   - At that decision token position, read `top_logprobs[pos]` (top-20 tokens) and aggregate probability mass `P(L) = sum exp(lp)` over surface variants matching each valid letter `L ∈ {A..chr(64+n_options)}` (e.g., `"C"`, `" C"`, `"(C"`, `"C)"`, ignoring whitespace/parens), renormalizing over observed valid letters when total valid mass `>= 0.05`:
     - `p_opt_chosen = P(X) / sum_L P(L)` (option-letter confidence)
     - `opt_margin = P(X) - max_{L != X} P(L)` (top-1 vs top-2 letter margin)
     - `opt_entropy = -sum_L p(L) log p(L)`
     - `answer_span_mean_lp` (mean token logprob strictly post-`<channel|>`) and `seq_mean_lp` (full trace mean logprob)
4. **Missing / Unparseable Confidence Handling (Fail-Loud, Zero Silent `-0.5` Substitution):**
   - If `extract_option_letter` returns `None`, `mode_compliant=False`, or the letter token cannot be aligned in `top_logprobs`, set `confidence_valid=False` and `p_opt_chosen=None` (logged explicitly in missing-confidence rates; triggers escalation under Adaptive Core and receives minimum tie-break weight `0.0` in confidence selection).
5. **Prespecified Confidence Calibration & Comparators (Frozen Pre-Reveal):**
   - Evaluates: (1) `K=1` standalone (`seed=0`), (2) `K=3` majority (`majority_shortest`), (3) **Prespecified Confidence Selection** (`sum(p_opt_chosen)` across agreeing candidates, fallback `exp(answer_span_mean_lp)` when `p_opt_chosen` absent, calibrated via ECE/Brier on `K=1` and out-of-fold temperature scaling without peeking at test accuracy), (4) **Adaptive Core** (escalate `c0` to `K=2/3` when `not confidence_valid`, `truncated`, `p_opt_chosen < tau_p` [prespecified `0.75`], or `opt_margin < 0.35`), (5) **500-Seed K- & Token-Matched Random** on identical `K=3` pool, and (6) **Oracle `pass@3`**.
   - **Compact Storage Guarantee:** Save ONLY compact text + scalar confidences + decision-position top-20 dict (`~0.11 KB/trace`), **NOT** full 20-token logprobs over all ~2,000 thinking tokens (saving `> 1.5 GB` of storage!).
6. **Primary & Exploratory Outcomes:** Primary = balanced-subject overall (`14` disciplines), non-math (`13` disciplines), Quantitative STEM (`5` disciplines), and Factual/Non-STEM (`6` disciplines) with paired prompt-level bootstrap (`B=10,000`, Holm-adjusted) and complete compute accounting. Individual disciplines (`15–50`/subj) are strictly exploratory.

### 2.3 Exact `GI-2` Cost, Runtime, Storage & Trade-Off Matrix (`rtx-pro-6000`, `$2.75/hr`, `$0` Sandbox)
Grounded in `..\edgethink_gi2_holdout\gi2_cost_model.json` (`3.9/3.8/3.9m` cold startups; `2,035.5 / 2,061.1 / 1,858.9` math-adjusted tok/attempt; `2,340 / 2,148 / 1,445 tok/s` at `c=32` -> `0.1558m` total GPU-min per question across all 3 models for Full `K=3`):

| `GI-2` Design Option | Scope (`14` Disc.) | Models | Pool / Logprobs | Exp Time / HF USD | Cap Time / HF USD | Parallel Wall (3 Jobs) | HF Storage | Matched-Random Control | Trade-Off & Recommendation |
|---|---|---|---|---:|---:|---:|---:|---|---|
| **`GI-2 210` Full `K=3`** | `210` (`15`/disc) | `3` (`H3, G-W4, BF16`) | Full `K=3`, `lp=20` | `44.3m` / **`$2.03`** | `67m` / **`$3.07`** | `~17.4m` | `0.07 GB` | Exact 500-seed K & token null `[p05, p95]` | Lowest-cost 3-model full pool; wider group CIs (`±2.4 pp` overall). |
| **`GI-2 280` Full `K=3` (Opt C)** | `280` (`20`/disc) | `3` | Full `K=3`, `lp=20` | `55.2m` / **`$2.53`** | `81m` / **`$3.72`** | `~21.9m` | `0.09 GB` | Exact 500-seed K & token null `[p05, p95]` | Solid 3-model baseline (`±2.1 pp` overall). |
| **`GI-2 420` Full `K=3`** | `420` (`30`/disc) | `3` | Full `K=3`, `lp=20` | `77.0m` / **`$3.53`** | `113m` / **`$5.18`** | `~30.9m` | `0.14 GB` | Exact 500-seed K & token null `[p05, p95]` | High efficiency sweet spot (`±1.7 pp` overall, `n=150` Quant STEM). |
| **`GI-2 700` Full `K=3` (Recommended in `$30` Plan)** | `700` (`50`/disc) | `3` | Full `K=3`, `lp=20` | `120.7m` / **`$5.53`** | `174m` / **`$7.98`** | `~48.9m` | `0.23 GB` | Exact 500-seed K & token null `[p05, p95]` | **Highest scientific rigor:** `±1.3 pp` overall SE, `n=250` Quant STEM, `n=300` Factual, `50`/disc exploratory precision! |
| `GI-2 280` Cond. Bare (Opt A) | `280` (`20`/disc) | `3` (`mean K≈1.45`) | Live cond., `lp=20` | `32.7m` / `$1.50` | `47m` / `$2.15` | `~13.5m` | `0.05 GB` | **NONE** (`~70%` lack `c1/c2`) | Cannot test matched-random; NOT equivalent to full pool! |
| `GI-2 280` Cond. + 1-Seed/HT (Opt A-1) | `280` (`20`/disc) | `3` (`union K≈1.77`) | Live cond. + 1-seed/HT | `37.4m` / `$1.71` | `57m` / `$2.61` | `~15.5m` | `0.06 GB` | Noisy 1-seed (`±2–3` items) or 30% HT | Dominated by `420`/`700` full pool under `$39.59` budget. |
| `GI-2 280` Cond. + 5-Seed (Opt A-2) | `280` (`20`/disc) | `3` (`union K≈2.32`) | Live cond. + 5-seed | `45.3m` / `$2.08` | `67m` / `$3.07` | `~18.5m` | `0.08 GB` | Only 5 seeds | Strictly dominated by `210` Full `K=3` (`$2.03/$3.07`, 500 seeds). |
| `GI-2 280` 2-Model Full `K=3` (Opt B) | `280` (`20`/disc) | `2` (`H3, G-W4`) | Full `K=3`, `lp=20` | `33.3m` / `$1.53` | `49m` / `$2.25` | `~17.2m` | `0.06 GB` | Exact 500-seed null (omits `BF16`) | Lower priority now that `$39.59` covers all 3 models cleanly. |

**Launch Command Pattern (When Authorized — 3 Parallel Isolated HF `rtx-pro-6000` Jobs, `--attempts 1`, In-Container `sha256sum -c`):**
```bash
# One isolated job per model (h3_qat_4, google_w4_qat, stock_bf16) running in parallel:
python3 -u scripts/edgethink/gi2_mmlu_pro_runner.py run \
  --model <ARM_ID> --blind-items /tmp/bundle_io/gi2_mmlu_pro_<N>_inference_blind.jsonl \
  --mode full_k3_logprobs --logprobs 20 --concurrency 32 --seed 0 \
  --out-dir /tmp/edgethink_gi2_<ARM_ID> --publish-dir /outputs/gi2_20261211/<N>/<ARM_ID>
```

---

## 3. Workstream E — Genuine Live Conditional Deployment Confirmation Design (**NOT Launched**)

### 3.1 Why This Experiment Is High-Priority
Revised `B3` measures shared-`K=5` pool generation costs and policy-attributed replay compute; it does **not** prove actual live end-to-end conditional GPU wall-clock savings. Our central research claim concerns **real resource-efficient intelligence** under actual conditional execution.

### 3.2 Strict Protocol Requirements (Frozen Before Execution; ZERO Pre-Generated Unused Candidates!)
1. **True Online Conditional Loop:** For each prompt in the batch: (a) generate `c0` only -> (b) run frozen `B1-R` v2 CPU routing decision (`< 2 ms`) -> (c) invoke bounded 9-tool `BasetenSandbox` check where applicable (Verified arm) -> (d) generate `c1` (and `c2` if triggered) **strictly and only for escalated items** -> (e) select final response. Never touch or reuse a pre-generated `K=5` pool!
2. **Workload Integrity (Zero Cherry-Picking):**
   - **Preferred:** A **prespecified independent `240`-item confirmation workload** generated from frozen `edgethink_eval_suite.py` using a new prespecified owner seed (`0` overlap with `Cal-72`, `Cal-36`, and `Final-300`), OR if re-running `Final-300` (`300` items) for operational timing parity, explicitly label it **operational deployment replication** (never a new independent capability test) and NEVER select a favorable subset of `Final-300` after seeing `B2`/`B3` results!
3. **Matched Baselines & Controlled Measurement:**
   - Identical prompts, identical `vllm-0.32.0-1.3.0` server settings (`max_model_len=16384`, `max_num_batched_tokens=16384`, `gpu_memory_utilization=0.85`, `--enable-prefix-caching`), identical `concurrency=32`, identical **8-prompt untimed warmup block** after cold startup so cold startup is reported separately from warmed serving wall time!
   - **Arms per model (`H3-QAT-4`, `Stock BF16`, `Google W4 QAT`):**
     1. `live_standalone_k1` (single-shot baseline)
     2. `live_balanced_core` (true conditional escalation, zero tools)
     3. `live_balanced_verified` (true conditional escalation + live `BasetenSandbox`, early-stop on `final_answer_sufficient` only)
     4. `live_matched_random` (dedicated live randomized escalation arm matching `live_balanced_core`'s empirical escalation rate, generating `c1/c2` only for randomly escalated items — zero unused candidates!)
   - **Mandatory Telemetry Recorded:** Cold startup wall time, warmup time, actual end-to-end GPU wall time (per arm & per repeated block), CPU routing overhead, Sandbox call count / latency / actual USD, request latency (`p50`, `p90`, `p95`), effective throughput (explicitly capturing reduced concurrency during smaller escalation waves!), peak `nvidia-smi` VRAM, **actual GPU-seconds per correct answer**, **total monetary USD per correct answer**, and **accuracy at matched measured GPU-second budgets**.

### 3.3 Costed Alternatives (Compact `$1.50–$2.00` Pilot vs. Substantial Expanded Campaign)
*(Grounded in measured `B1-R` / `eval80` RTX PRO 6000 rates, explicitly accounting for lower effective concurrency `~1,334–1,912 tok/s` H3 / `~780–1,236 tok/s` BF16 during sparse escalation waves!)*

| Option | Workload & Repeats | Models & Arms | Exp Time / HF USD | Cap Time / HF USD | Sandbox USD | Parallel Wall | HF Storage | Scientific Strength |
|---|---|---|---:|---:|---:|---:|---:|---|
| **E-Compact (`$1.50–$2.00` Target)** | `120` independent items × `1` block | `2` (`H3`, `BF16`): Standalone + Live Bal. Core + Live Bal. Verified | `31.0m` / **`$1.42`** | `43m` / **`$1.97`** | `$0.02` | `~18m` (2 jobs) | `0.02 GB` | Fits tight `<$2.00` cap; omits Google W4, live random arm, and repeat variance. |
| **E-Standard (3-Model Single Block)** | `240` independent items × `1` block | `3` (`H3`, `G-W4`, `BF16`): Standalone + Live Bal. Core + Live Bal. Verified + Live Matched-Random | `62.5m` / **`$2.86`** | `90m` / **`$4.13`** | `$0.05` | `~26m` (3 jobs) | `0.05 GB` | Full 3-model live conditional + live matched-random on 240 items; single timing pass. |
| **E-Substantial (Recommended in `$30` Plan)** | `240` items (`80`-item × **3 repeated timed blocks** on same server -> `n=240` accuracy + `3`-block timing CI!) + `H3` **`12 GiB` live conditional proxy** | `3` (`H3`, `G-W4`, `BF16`): Standalone + Live Bal. Core + Live Bal. Verified + Live Matched-Random + `H3` `12 GiB` allocator-proxy live pass | `102.1m` / **`$4.68`** | `147m` / **`$6.75`** | `$0.08` | `~36m` (3–4 jobs) | `0.08 GB` | **Definitive systems proof:** repeated-block wall-clock CIs, p50/p95 latency, GPU-s/correct, USD/correct across all 3 models + `12 GiB` memory-constrained live conditional serving! |

---

## 4. Expanded Up-to-`$30` Supplementary Research Campaign Proposal (Post-B2/B3; **NOT Authorized Yet**)

### 4.1 Complete Ranked Candidate Portfolio (All 6 Supplementary Workstreams)

| Rank | ID & Experiment | Scientific Value & Question Answered | Exp HF USD | Cap HF USD | Other Provider USD | Parallel Wall / Total GPU-min | Eng. Effort | Storage (GB) | Rubric Pillars Strengthened |
|---:|---|---|---:|---:|---:|---:|---|---:|---|
| **1** | **S1 (`E-Substantial`):** 3-Model Genuine Live Conditional Deployment Confirmation (`240` items, 3 repeated blocks, live matched-random + `H3` `12 GiB` live proxy) | Proves **real end-to-end conditional GPU wall-clock & USD/correct savings** (never pre-generating unused candidates) under matched baselines and `12 GiB` envelope. | **`$4.68`** | **`$6.75`** | `$0.08` Sbx | `~36m` / `102m` (4 parallel jobs) | Medium (`~2h` clean live runner + tests) | `0.08` | **Objective Result + Usefulness + Baseten Track** |
| **2** | **S2 (`GI-2 700`):** `700`-Question (`50/disc × 14`) Multi-Discipline MMLU-Pro Holdout (`3` models, Full `K=3`, Live `logprobs=20` Confidence + 500-Seed Random) | Definitive multi-discipline general-intelligence test (`±1.3 pp` overall SE; `n=250` Quant STEM vs `n=300` Factual): tests whether true option-level logprob confidence beats token-matched random where length failed (`GI-1`). | **`$5.53`** | **`$7.98`** | `$0.00` | `~49m` / `121m` (3 parallel jobs) | Medium (`~2h` `gi2_mmlu_pro_runner.py` + `logprobs=20` tests) | `0.23` | **Objective Result + Data & Eval + Writeup** |
| **3** | **S3 (`Final-300` 3-Seed Robustness):** `2` Additional Inference Seeds (`seeds 1, 2`) on `Final-300` for Frozen Policies (`Standalone`, `Bal. Core`, `Bal. Verified`, `3` models) | Eliminates single-seed variance objection on `Final-300`, matching Sealed 590's 3-seed rigor across all 3 primary models. | **`$3.63`** | **`$5.23`** | `$0.08` Sbx | `~32m` / `79m` (3 parallel jobs) | Low (`~30m`, reuses frozen `plan_b_campaign.py` with `--seed 1`/`2`) | `0.09` | **Objective Result + Data & Eval** |
| **4** | **S4 (Isolated Advanced Olympiad Math Holdout):** `200` Hard Math Items (`120` `Omni-MATH` + `50` pre-2024 `AIME 1983–2023` + `30` `TheoremQA` math; 5-level dedup vs train & sealed `AIME 24–26`; `K=5`, `3` models, zero AIME tuning!) | Directly tests whether frozen own-model adaptive `Core` closes `H3-QAT-4`'s sole major standalone weakness (hard olympiad `-11.85 pp` relaxed / `40%` truncation on AIME) on a strictly disjoint advanced holdout. | **`$4.96`** | **`$7.11`** | `$0.00` | `~46m` / `108m` (3 parallel jobs) | Medium (`~1.5h` dedup builder + reuses `plan_b_campaign.py`) | `0.12` | **Objective Result + Data & Eval + Writeup** |
| **5** | **S5a (Unseen `IFEval-350` + `BFCL-300` Non-STEM Recovery):** `650` completely unseen real-world instruction & tool-calling items from already-downloaded `google/IFEval` & `BFCL v3` (`3` models: `Standalone` vs `Fast Core` 1-retry repair vs `K=3`) | Highest ROI per dollar (`$1.47` exp!): proves non-STEM structural/schema recovery generalizes to `650` unseen public items, contrasting `H3`'s native tool syntax with `BF16` & `Google W4`. | **`$1.47`** | **`$2.25`** | `$0.00` | `~13m` / `32m` (3 parallel jobs) | Low (`~45m`, reuses `general_retention.py` + `edgethink_live_runner.py`) | `0.05` | **Usefulness + Data & Eval + Objective Result** |
| **6** | **S6 (Validated Behavioral Audit — Separate Baseten Model API Pool):** Scaled blinded error study (`3,490` traces `$8.53` or `8,050` traces `$17.35`), **strictly post-human-30-item check** | Explains *why* compressed models fail, loop, truncate, and recover across 7 models & multidomain archives using separate `$98.48` Baseten API balance (`$0.00` HF!). | **`$0.00` HF** | **`$0.00` HF** | **`$8.53–$17.35` Baseten API** | `~20–30m` | Medium (`~1h` archive flag + MMLU-Pro allowlist) | `0.04` (local) | **Writeup + Baseten Track + Data & Eval** |
| *Alt* | **S5b (Graduate Science Holdout):** `200` `GPQA-Extended` + `200` `SuperGPQA` (`400` items, `3` models, `K=3` + `lp=20`) | Optional graduate-level science/humanities extension if S4 or S2 is scaled down. | `$3.65` | `$5.35` | `$0.00` | `~32m` / `80m` | Low (reuses `GI-2` runner) | `0.13` | Data & Eval + Objective Result |

### 4.2 Recommended Coherent Campaign (`<= $30` Post-B2/B3 Non-Personal HF Funding + Storage & Contingency Reconciliation)

- **Recommended Full Supplementary Package (`S1 + S2 [700] + S3 + S4 + S5a` on HF + conditional `S6` on Baseten Model APIs):**
  - **Total HF Expected Spend:** **`$20.27`** (`S1 $4.68 + S2 $5.53 + S3 $3.63 + S4 $4.96 + S5a $1.47`)
  - **Total HF Hard Cap Sum:** **`$29.32 <= $30.00`** (`S1 $6.75 + S2 $7.98 + S3 $5.23 + S4 $7.11 + S5a $2.25`)
  - **Total Baseten Sandbox:** **`$0.16`** (well inside `~$99.72` remaining Sandbox credits)
  - **Post-Campaign HF Contingency:** Even if **every single job** hit its hard cap (`B2+B3 $8.40 + Supp $29.32 = $37.72`), remaining non-personal HF stays **`+$1.87` positive** (`$39.59 - $37.72`); at expected spend (`$5.75 + $20.27 = $26.02`), **`$13.57` non-personal HF** remains unspent — and the **`$20.00` protected HF reserve, `$30.00` protected Modal reserve, `$9.00` Modal final-val, `$8.78` Modal dev, and `$30.00` personal funds remain 100% untouched!**
  - **Parallel Execution Timeline:** Running 3 isolated per-model HF `rtx-pro-6000` jobs concurrently per stage compresses `442` GPU-minutes (`7.4` GPU-hours) into **~`2.9` hours of wall-clock GPU time**, completing comfortably on Friday Dec 11 with a full 48+ hours remaining before Sunday Dec 13 12:00 PM EST for final scoring, writeup synthesis, video, HF Space demo, and clean submission verification!
  - **Strict HF Storage Reconciliation (`< 95.0 GB` Cap):**
    - Current live conservative HF total: **`93.194 GB`** (`69.383 GB` private bucket + `23.811 GB` repos)
    - `+ B2 + Revised B3`: `+0.250 GB` -> `93.444 GB`
    - `+ Compressed sanitized trajectories archive`: `+0.060 GB` -> `93.504 GB`
    - `+ S1 (0.08) + S2-700 (0.23) + S3 (0.09) + S4 (0.12) + S5a (0.05)`: `+0.570 GB` -> **`94.074 GB < 95.0 GB`** (**`0.926 GB` total headroom**, bucket `~70.20 GB << 82.5 GB` cap!).
- **Conservative Fallback Package (if `B2`/`B3` reveals negative/inconclusive adaptive signal or tighter lag):** Run `S2 (GI-2 420: $3.53/$5.18)` + `S5a ($1.47/$2.25)` + `S1-Compact ($1.42/$1.97)` = **`$6.42` exp / `$9.40` cap** (`0.21 GB` storage) — explicitly obeying *"Maximize scientific contribution before the submission deadline, not credit consumption."*

**NONE of S1–S6 are authorized or launched yet. Final selection awaits settled `B2` + `Revised B3` outcomes and explicit owner authorization.**
