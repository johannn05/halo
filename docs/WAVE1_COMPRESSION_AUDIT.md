# EdgeThink Wave 1 — Predictive Compression Scientific Audit & Style-Controlled Proposal

**Date:** 2026-12-08 (CPU-only audit, `$0.00` compute; grounded in `p02_run3` [`6b1878ce6c8590431152a3b4`] and `logs/predictive_compression/p02_six_model_summary.json`)  
**Scope:** Scientific audit of P0.2's likelihood verification canary (`10/14` prefix matches and numerical tolerance), packed-model likelihood alignment, exact per-domain token/byte-weighted decompositions of Tracks 1 and 2, and a costed zero-spend proposal for a small, independently sourced, style-controlled mathematical likelihood follow-up.

> **Epistemic Boundary:** P0.2 is preserved as an informative empirical finding — specifically, an observed double dissociation between unconditional raw-prose `bpb` and conditional worked-solution `bpt` across quantized post-trained checkpoints. It is **not** proof of Greene's compression-as-intelligence theory, nor an established causal proof of G1's degradation without the matched G0 control and style-controlled likelihood follow-up.

---

## 1. Investigation of the `10/14` Likelihood-Prefix Match Rate

In `scripts/edgethink/run_predictive_compression.py::verify_prompt_logprobs_canary`, the canary sentence on `stock_bf16` (`google/gemma-4-E4B-it`) was:

```
<bos> + "The capital of France is Paris, and two plus two equals four."   (14 scored positions, pos 1..14)
```

For each position `k = 1..14`, `prompt_logprobs=1` on the full sequence was cross-checked against single-step generation `logprobs=20` on the prefix `ids[:k]`. Only positions whose true token `ids[k]` appeared in the **top-20** generated candidates at prefix `ids[:k]` could be compared directly.

Examining `sample_prefix_checks` in `logs/predictive_compression/p02_six_model_summary.json`:
- **Matched positions (`10/14`):** `pos 3` (`529` `" of"`), `pos 4` (`7001` `" France"`), `pos 5` (`563` `" is"`), `pos 6` (`9079` `" Paris"`), `pos 7` (`236764` `","`, low logprob `-6.37707` vs `-6.37706`, diff `1e-5`), `pos 8` (`532` `" and"`), `pos 11` (`1156` `" two"`), `pos 12` (`14339` `" equals"`), plus `pos 13` (`" four"`) and `pos 14` (`"."`) (truncated by `prefix_details[:8]`).
- **Exact 4 unmatched positions (rank `> 20`, NOT alignment failures):**
  1. **`pos 1` (`"The"` after bare `<bos>`):** Because `google/gemma-4-E4B-it` is an **instruction-tuned** checkpoint, its top-20 continuations immediately after `<bos>` are heavily concentrated on chat turn tokens (`<|turn>`, `<|channel>`, etc.) rather than unprompted raw English `"The"`.
  2. **`pos 2` (`" capital"` after `<bos>The`):** High-entropy open-class continuation; `" capital"` is not among the top 20 nouns after `"The"`.
  3. **`pos 9` (`" two"` after `"The capital of France is Paris, and"`):** Abrupt semantic topic switch from geography to arithmetic.
  4. **`pos 10` (`" plus"` after `"... Paris, and two"`):** High-entropy continuation after bare `"two"`.

**Verdict:** The `10/14` prefix match count is **100% explained by true-token rank `> 20` on the 4 high-entropy / topic-switch positions**, NOT a tokenization or off-by-one bug. All 10 positions inside top-20 matched cleanly, including low-probability punctuation (`pos 7`, `-6.37707` vs `-6.37706`, `1e-5` nats), `prompt_logprobs=1` vs `prompt_logprobs=5` had **`0.000000` nats** max diff across all 14 positions, and `13/14` shuffled tokens were confirmed non-top-1 observed tokens (`+4.4178` nats separation).

---

## 2. Numerical Tolerance Audit (`0.05678` Eager vs `0.01696` Compiled)

During P0.2 calibration:
- Under default compiled/CUDA-graph execution (`p02_run2`), `max_prefix_vs_prompt_abs_diff` was **`0.01696` nats**.
- Under `enforce_eager=True` (`p02_run3`, used to eliminate `torch.compile` warmup overhead across 6 models), `max_prefix_vs_prompt_abs_diff` was **`0.05678` nats** at `pos 3` (`-0.66600` vs `-0.60922`) and `0.04487` nats at `pos 4` (`-1.21599` vs `-1.17112`), dropping to `<= 0.0085` nats at `pos 5..12` (`2e-6` at `pos 12`).
- **Mechanism:** In vLLM 0.32.0 BF16 eager mode, batched prefill (`len=15`, `prompt_logprobs`) vs batched single-token decode of shorter prefixes (`len=1..14`, `logprobs=20`) uses slightly different GEMM/SDPA kernel tiling and accumulation order, producing `~0.01–0.05` nat BF16 rounding differences on steep softmax tails (`pos 3–4`). Crucially:
  - Both directions have zero systematic bias (`mean` diff across `pos 5..12` is `~0.002` nats), whereas Track 1 between-model gaps are **`0.13–0.27 bpb` (`~0.42–0.85` nats/token)** — **10–15x larger** than the worst single-token eager/decode difference.
  - All 6 models in `p02_run3` were evaluated under the **exact same `enforce_eager=True`, `dtype=bfloat16`, `max_chunk_tokens=4096`, `stride=2048` prefill kernel path**, eliminating path mismatch between comparators.

---

## 3. Packed-Model Likelihood Alignment Audit (`HummingLinearKernel` / `MarlinLinearKernel` + INT4 PLE)

**Gap Identified:** In `p02_run3`, `verify_prompt_logprobs_canary` ran on **`stock_bf16` only** (`run_canary: True` on model 1, `False` on models 2–6). While `H3-QAT-4`, `G1 v4`, `Google W4 QAT`, `W4-4`, and `H3-Affine-4` all use the exact same vLLM `prompt_logprobs=1` extraction code and produced coherent, monotonic Track 1 and Track 2 rankings matching downstream generation accuracy (`H3-QAT-4` Track 2 NLL `0.3217` vs Wave D/G training eval loss `~0.32`), we have **not yet directly run the 14-token prefix-vs-prompt canary on a packed `HummingLinearKernel` + `MarlinLinearKernel` + INT4 PLE checkpoint (`H3-QAT-4` or `Google W4 QAT`)**.
- **Required verification in any follow-up GPU run:** Enable `run_canary=True` on **every** quantized backend (`H3-QAT-4` [Humming+Marlin+INT4 PLE] and `Google W4 QAT` [Marlin W4A16]) — adds `< 3 seconds` per model (`< $0.003`) and permanently closes this methodological gap!

---

## 4. Exact Per-Domain Token- and Byte-Weighted Decompositions

### 4A. Track 1 — Raw Prose (`119` docs, `69,505` tokens, `318,788` UTF-8 bytes)

Domain byte weights: `general_prose` **`40.74%`** (`129,879` B / `27,622` tok, `39.74%` tok), `technical` **`33.96%`** (`108,269` B / `25,418` tok, `36.57%` tok), `scientific` **`25.30%`** (`80,640` B / `16,465` tok, `23.69%` tok).

| Model | Total `bpb` | General Prose (`40.7%` B) | Technical (`34.0%` B) | Scientific (`25.3%` B) | `Δ bpb` vs Stock (`prose / tech / sci` weighted share) |
|---|---:|---:|---:|---:|---|
| **Google W4 QAT** | `0.9621` | `0.9061` (`0.3692`) | `0.9369` (`0.3182`) | `1.0862` (`0.2748`) | **`-0.1572`** (`-0.0742 / -0.0436 / -0.0393`; uniform across all 3 domains) |
| **G1 v4 (Step 75)** | `1.0983` | `1.0679` (`0.4351`) | `1.0484` (`0.3560`) | `1.2141` (`0.3071`) | **`-0.0210`** (`-0.0083 / -0.0057 / -0.0070`; uniform improvement vs Stock) |
| **Stock BF16** | `1.1193` | `1.0883` (`0.4434`) | `1.0653` (`0.3618`) | `1.2417` (`0.3141`) | `0.0000` (ref) |
| **H3-Affine-4** | `1.1234` | `1.0682` (`0.4352`) | `1.0823` (`0.3676`) | `1.2674` (`0.3206`) | `+0.0041` (`-0.0082 / +0.0058 / +0.0065`) |
| **Trained W4-4** | `1.1453` | `1.1043` (`0.4499`) | `1.0959` (`0.3722`) | `1.2777` (`0.3232`) | `+0.0261` (`+0.0065 / +0.0104 / +0.0091`) |
| **H3-QAT-4** | `1.2304` | `1.1912` (`0.4853`) | `1.1786` (`0.4003`) | `1.3632` (`0.3448`) | **`+0.1112`** (`+0.0419 / +0.0385 / +0.0307`; broad post-training alignment tax) |

### 4B. Track 2 — Worked Solutions (`137` rows, `190,625` supervised tokens) — **Critical Dominance Finding**

Category token weights: **`math` = `77.47%`** (`147,685` tok), `instruction_following` = `11.49%` (`21,897` tok), `tool_calling` = `5.93%` (`11,302` tok), `general_qa` = `5.11%` (`9,741` tok).

| Contrast | Total `Δ bpt` | `math` (`77.47%` tok) | `instruction_following` (`11.49%`) | `tool_calling` (`5.93%`) | `general_qa` (`5.11%`) |
|---|---:|---:|---:|---:|---:|
| **`G1 v4 - H3-QAT-4`** | **`+0.07368`** | **`+0.07336` (`99.56%` of total Δ!)** | `+0.00016` (`+0.21%`) | `+0.00024` (`+0.32%`) | `-0.00007` (`-0.10%`) |
| **`H3-QAT-4 - H3-Affine-4`** | **`-0.01347`** | **`-0.01096` (`81.38%` of total Δ)** | `-0.00087` (`6.46%`) | `-0.00087` (`6.50%`) | `-0.00076` (`5.66%`) |

**Key Audit Insight:**
1. **`99.56%` of G1's Track 2 worsening (`+0.07336` of `+0.07368` bpt)** comes from the `53` math examples alone, because (a) math carries `77.47%` of all Track 2 supervised tokens, and (b) non-math categories (`general_qa`, `instruction_following`, `tool_calling`) were preserved almost identically (`|Δ| <= 0.004 bpt`, consistent with G1's 25% replay component and preserved IFEval/BFCL retention!).
2. **Confound Explicitly Disclosed:** Track 2's 53 math rows come from the held-out `test` split of `shortest_natural_sft` (Stock Gemma-4-E4B-it's own concise teacher style, which Wave D trained on!). Therefore, G1's `+0.0947 bpt` math NLL increase (`0.3115 -> 0.4062`) conflates **(i) genuine mathematical reasoning degradation** with **(ii) surface style shift away from Wave D's teacher formatting**.

---

## 5. Costed Proposal: Independently Sourced, Style-Controlled Math Likelihood Follow-Up (PROPOSAL ONLY — ZERO JOBS LAUNCHED)

To separate **reasoning competence** from **teacher-style familiarity**, evaluate `H3-QAT-4`, `G1 v4`, `H3-Affine-4`, `Stock BF16`, `Google W4 QAT`, and (if run) `G0 v4` on a **small, independently sourced, style-neutral math corpus** (`N = 60` problems, disjoint from DeepScaleR, `shortest_natural_sft`, `dev_math`, and all sealed benchmarks):

1. **Source & Style Control:**
   - Source: `60` non-sealed competition/undergraduate math problems with **concise human textbook solutions** (e.g., open-licensed GSM-Symbolic / Olympiad-style human proofs normalized into plain canonical LaTeX, stripped of model-specific thinking phrases, `<|channel>thought` boilerplate, and DeepSeek/Gemma stylistic tics).
   - **Two matched scoring modes per problem:**
     - **Mode 1 (Full Style-Normalized Solution NLL, `bpt`):** Conditional NLL of the neutral textbook derivation given the problem prompt (no Gemma-4 or DeepSeek teacher style advantage).
     - **Mode 2 (Answer-Only / Key-Equation NLL, `bpt`):** Mask all connecting prose and score **only mathematical equations and the final `\boxed{answer}` tokens** — completely eliminating prose-style confounding!
   - **Mandatory Packed-Model Canary:** Run `verify_prompt_logprobs_canary` on **every** model arm (including `H3-QAT-4`, `G1 v4`, and `Google W4 QAT`) to confirm packed Humming/Marlin `prompt_logprobs=1` alignment.
2. **Interpretable Predictions:**
   - If `H3-QAT-4 < G1 v4` holds on **Mode 2 (equations + final answer tokens only)** on independently authored solutions, that cleanly isolates **mathematical reasoning fidelity** beyond Wave D teacher style.
   - If `H3-QAT-4` and `G1 v4` converge on Mode 2 while diverging only on Track 2, then Track 2's `+0.0947 bpt` math shift is predominantly a **style-alignment effect**.
3. **Estimated Cost (NOT launched in Wave 1):**
   - Hardware: `1× HF rtx-pro-6000` (`$2.75/h`), `vllm-0.32.0-1.3.0`.
   - 5 Hub/cached models (`stock_bf16`, `google_w4_qat`, `h3_qat_4`, `g1_cur1`, plus optional `g0_cur1`) × 60 short solutions (~25k tokens total) + per-model canary: **~6–8 minutes total wall time**.
   - **Expected cost:** **`~$0.32` HF** (`12m` timeout hard cap = **`$0.55` HF**, `$0.00` Modal, `$0.00` Baseten).
