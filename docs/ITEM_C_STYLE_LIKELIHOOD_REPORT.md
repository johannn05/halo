# Item C — Complete Seven-Model Style-Controlled Predictive Likelihood Report

**Date:** 2026-12-09  
**Jobs:**
- `6b18fae26c85904311537037` (`stock_bf16`, `324s`, `$0.2475` HF)
- `6b18fd576c85904311537239` (`google_w4_qat`, `h3_qat_4`, `g1_cur1`, `w4_4`, `h3_affine_4`, `581s`, `$0.4438` HF)
- `6b194f7c6c8590431153d1c9` (`g0_cont1` + final-answer numerical precision probe, `113s`, **`$0.0863` HF <= `$0.25` completion cap**)  
**Total Item C HF Expenditure:** `$0.6913` (overnight) + `$0.0863` (completion) = **`$0.7776` HF** (`1,018s` across all 7 models)  
**Artifacts:** `artifacts/predictive_compression/style_controlled_math_60.jsonl` (`b0619e5a...`), `logs/predictive_compression/w2_style_controlled_7model_summary.json`

---

## 1. Corpus, Token-Weighting Methodology & Provenance

- **Frozen independent corpus:** `60` freshly constructed multi-domain mathematical problems (`10` each: algebra, number theory, combinatorics, geometry, calculus, linear algebra) with concise verified derivations (`Style A`: `5,812` full-solution / `4,118` equation / `116` final-answer tokens) and `20` paired mathematically equivalent numbered-step rewrites (`Style B`: `1,344` full / `717` equation / `33` final-answer tokens). Verified `0` overlaps across all 5 matching levels against `dev_math`, `validation_160_v2`, `eval_80`, `G1 v4`, and `G0 v5`.
- **Token-weighting methodology:** Aggregate BPT is **token-weighted across all scored tokens** (`sum_i sum_nll_i / (ln(2) * sum_i n_tokens_i)`). Paired 95% CIs resample the `60` (cross-model) or `20` (Style B vs Style A) **problem clusters** (`4,000` bootstrap draws, `seed=20261209`), recomputing each arm's own token-weighted BPT ratio inside every resample (handling unequal token counts cleanly between Style B and Style A).

---

## 2. Complete Seven-Model Results & Per-Model Canaries

All **7/7** models passed the per-model packed-likelihood canary (`10/10` top-20 prompt-vs-prefix positions matched, `max_diff_1_vs_5_nats = 0.0`, coherent NLL `3.95`–`4.70` vs shuffled NLL `8.00`–`9.60` nats).

| Model (`Serialized Bytes`) | `dev_math` Strict Seed-0 | **Full Solution `bpt`** (`Style A`, 60 items) | **Equation `bpt`** (`Style A`, 4,118 tok) | **Final Answer `bpt`** (`Style A`, 116 tok) | **Style Gap `B - A` Full `bpt`** (`n=20`, 95% CI) | Open-Prose Canary Max Err (`bpt`) |
|---|---:|---:|---:|---:|---:|---:|
| `Stock BF16` (`15.99 GB`) | `58.67%` | `2.4072` | `1.1712` | **`0.00291`** | `+0.6029 [+0.4055, +0.8324]` | `0.0819` |
| `G0 v5` (`5.91 GB`, `85c3304d...`) | `54.67%` | `2.3495` | `1.1068` | **`0.00614`** | `+0.6887 [+0.5378, +0.8822]` | `0.1794` |
| `Trained W4-4` (`6.10 GB`) | `57.33%` | `2.2207` | `1.0243` | **`0.00616`** | `+0.6199 [+0.5019, +0.7716]` | `0.0135` |
| `H3-QAT-4` (`5.91 GB`) | `56.67%` | `2.4134` | `1.1432` | **`0.00689`** | `+0.7214 [+0.5594, +0.9253]` | `0.0334` |
| `G1 v4` (`5.91 GB`, **FAILED**) | `42.67%` | **`1.4843`** | `0.7042` | `0.00978` | `+0.6680 [+0.5559, +0.7938]` | `0.1329` |
| `H3-Affine-4` (`5.91 GB`) | `46.67%` | `2.1259` | `0.9897` | `0.01379` | `+0.6759 [+0.5568, +0.8237]` | `0.0288` |
| `Google W4 QAT` (`11.51 GB`) | `53.33%` | `1.6668` | **`0.6954`** | `0.01595` | `+0.5216 [+0.3902, +0.6724]` | `0.1785` |

---

## 3. Paired Bootstrap Contrasts (`Style A`, `n=60` Problem Clusters, 4,000 Resamples)

| Contrast (`Arm - Base`) | Full Solution `Δ bpt` (95% CI) | Equation `Δ bpt` (95% CI) | Final Answer `Δ bpt` (95% CI) | Precision Verdict (Final Answer) |
|---|---:|---:|---:|---|
| `H3-QAT-4 - Stock BF16` | `+0.0061 [-0.0409, +0.0550]` | `-0.0280 [-0.0768, +0.0249]` | `+0.00398 [+0.00227, +0.00600]` | Resolved (`33x` RMS) |
| `H3-QAT-4 - Google W4 QAT` | `+0.7466 [+0.6682, +0.8269]` | `+0.4477 [+0.3784, +0.5217]` | **`-0.00906 [-0.01154, -0.00662]`** | Resolved (`76x` RMS) |
| `H3-QAT-4 - H3-Affine-4` (QAT recovery) | **`+0.2874 [+0.2693, +0.3057]`** | **`+0.1535 [+0.1325, +0.1752]`** | **`-0.00690 [-0.00896, -0.00516]`** | Resolved (`58x` RMS) |
| `G1 v4 - H3-QAT-4` | **`-0.9291 [-0.9783, -0.8798]`** | **`-0.4390 [-0.4894, -0.3874]`** | **`+0.00288 [+0.00143, +0.00431]`** | Resolved (`24x` RMS) |
| **`G0 v5 - H3-QAT-4`** | `-0.0638 [-0.0750, -0.0528]` | `-0.0364 [-0.0449, -0.0278]` | `-0.00075 [-0.00169, +0.00003]` | **Exploratory / Unresolved** (CI crosses 0) |
| **`G0 v5 - G1 v4`** | **`+0.8653 [+0.8261, +0.9040]`** | **`+0.4026 [+0.3579, +0.4464]`** | **`-0.00364 [-0.00502, -0.00238]`** | Resolved (`31x` RMS) |
| `G0 v5 - Stock BF16` | `-0.0577 [-0.0999, -0.0156]` | `-0.0644 [-0.1108, -0.0158]` | `+0.00323 [+0.00193, +0.00486]` | Resolved (`27x` RMS) |
| `H3-QAT-4 - Trained W4-4` | `+0.1926 [+0.1609, +0.2233]` | `+0.1189 [+0.0917, +0.1484]` | `+0.00073 [-0.00076, +0.00242]` | **Exploratory / Unresolved** (CI crosses 0) |

---

## 4. Direct Packed-Kernel Numerical Precision Probe on Final-Answer Positions (`g0_cont1`)

To test whether packed INT3/INT4 kernel numerical noise (`0.0135`–`0.1794 bpt` on high-entropy open-prose canary tokens where `NLL ~ 4.0 nats`) invalidates the tiny `0.003`–`0.016 bpt` final-answer contrasts, we ran a direct numerical precision probe specifically on all **`30` `final_answer_positions`** across the first `20` `Style A` items inside the same `g0_cont1` vLLM session:
- **`top20_matched_positions`:** `30 / 30` (`100%`).
- **`prompt_logprobs=1` vs `prompt_logprobs=5`:** max abs diff = **`0.000418 bpt`** (`0.000290` nats).
- **Prefix-step single-token decode (`max_tokens=1, logprobs=20`) vs full-sequence `prompt_logprobs=1`:**
  - **Mean abs diff:** **`0.0000539 bpt`** (`5.4 × 10^-5` bpt — `~3,300x` smaller than open-prose canary jitter!)
  - **RMS diff:** **`0.000119 bpt`** (`1.2 × 10^-4` bpt)
  - **Max abs diff:** **`0.000516 bpt`** (`0.000358` nats)
  - **Signed bias:** **`+0.0000161 bpt`** (`1.6 × 10^-5` bpt)

**Mechanism & Precision Boundary:** Softmax saturation at high-confidence `\boxed{...}` positions (`p ≈ 0.995`, derivative `1 - p ≈ 0.005`) strongly attenuates logit perturbations. Consequently:
1. The larger final-answer contrasts (`|Δ| = 0.0029`–`0.0091 bpt`, e.g., `H3-QAT-4 vs H3-Affine-4`, `H3-QAT-4 vs Google W4 QAT`, `G0 v5 vs G1 v4`, `G1 v4 vs H3-QAT-4`) are **`24x`–`76x` larger than the measured `0.000119 bpt` RMS jitter** and cleanly resolved by paired item-bootstrap CIs.
2. Sub-millibit contrasts (`G0 v5 vs H3-QAT-4` `-0.00075 bpt`, `H3-QAT-4 vs W4-4` `+0.00073 bpt`) sit near the single-position max jitter and have 95% CIs crossing zero — **labeled strictly exploratory / unresolved**.
3. **Remaining caveats:** (a) The direct final-answer precision probe was run on `g0_cont1` (same Humming/Marlin/INT4-PLE kernel family as `h3_qat_4`, `g1_cur1`, `h3_affine_4`, but not individually re-run on `google_w4_qat` or `stock_bf16`); (b) **teacher-forced conditional prediction MUST NOT be equated with autonomous multi-step reasoning**, causal proof, or a universal measure of intelligence.
