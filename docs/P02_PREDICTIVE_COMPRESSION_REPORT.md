# EdgeThink P0.2 — Six-Model Predictive Compression & Two-Part MDL Report

**Execution:** HF `rtx-pro-6000` (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`), `p02_run3` (`6b1878ce6c8590431152a3b4`, `694 s`, `$0.5301` HF; cumulative P0.2 incl. canary calibration runs `p02_run1` `$0.1490` + `p02_run2` `$0.0901` = **`$0.7692`** <= `$1.75` cap).  
**Summary JSON:** `logs/predictive_compression/p02_six_model_summary.json`  
**Frozen Corpora:**
- **Track 1 (Unconditional Raw Prose):** `artifacts/predictive_compression/track1_raw_prose.jsonl` (`1b1e3865...`, `119` held-out public docs: `54` Dec 2026 arXiv science abstracts, `40` Dec 2026 CS arXiv + IETF RFCs, `25` CC-BY-SA Wikipedia prose articles; `69,505` tokens, `318,788` UTF-8 bytes; zero overlap with Wave D / Wave G training).
- **Track 2 (Conditional Worked Solutions):** `artifacts/predictive_compression/track2_worked_solutions.jsonl` (`ca3a9f1c...`, `137` held-out `shortest_natural_sft` test rows: `53` math, `35` instruction-following, `39` tool-calling, `10` general QA; `190,625` supervised tokens with prompt + 3-token `<|turn>model\n` header strictly masked).

---

## 1. Native vLLM `prompt_logprobs=1` Likelihood-Alignment Canary (`stock_bf16`)

Passed prior to scoring models 2–6:
- `prompt_logprobs=1` vs `prompt_logprobs=5` max absolute diff across all 14 positions: **`0.000000` nats** (exact identity).
- Prefix-by-prefix next-token `logprobs=20` alignment cross-check: **`10/14`** positions matched in top-20; `max_abs_diff = 0.05678` nats (`pos 7` low-prob token `-6.37707` vs `-6.37706`, diff `1e-5`; `pos 12` diff `2e-6`) — confirming zero off-by-one shift and true observed-token log-likelihoods (not top-1 substitution).
- Non-top-1 observed tokens returned on shuffled sequence: **`13/14`**.
- Coherent vs randomly permuted token multiset NLL: **`4.0394` vs `8.4572` nats** (`+4.4178` nats separation).

---

## 2. Track 1 — Six-Model Unconditional Raw-Prose Compression (`119` Docs, `69,505` Tok, `318,788` Bytes)

| Model | Measured `model.safetensors` Bytes (`GiB`) | `NLL` (nats/tok) | `bpt` | `bpb` | `Δ bpb` vs Stock BF16 `[95% paired bootstrap CI]` | Sci `bpb` | Tech `bpb` | Prose `bpb` |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **Google Official W4 QAT** | `11,513,861,828` (`10.723`) | **3.0587** | **4.4128** | **0.9621** | **`-0.1572` `[-0.1666, -0.1471]`** | 1.0862 | 0.9369 | 0.9061 |
| **G1 v4 (Step 75)** | `5,914,469,108` (`5.508`) | **3.4915** | **5.0372** | **1.0983** | **`-0.0210` `[-0.0258, -0.0165]`** | 1.2141 | 1.0484 | 1.0679 |
| **Stock BF16** | `15,992,595,884` (`14.894`) | 3.5583 | 5.1336 | 1.1193 | `0.0000` (ref) | 1.2417 | 1.0653 | 1.0883 |
| **H3-Affine-4** (Pre-Wave-D PTQ) | `5,914,469,108` (`5.508`) | 3.5713 | 5.1523 | 1.1234 | `+0.0041` `[-0.0020, +0.0106]` | 1.2674 | 1.0823 | 1.0682 |
| **Trained W4-4** (Conv W4 + INT4 PLE) | `6,095,091,300` (`5.677`) | 3.6412 | 5.2532 | 1.1453 | `+0.0261` `[+0.0212, +0.0311]` | 1.2777 | 1.0960 | 1.1043 |
| **H3-QAT-4** (Flagship Fallback) | `5,914,469,108` (`5.508`) | 3.9117 | 5.6434 | 1.2304 | `+0.1112` `[+0.1054, +0.1172]` | 1.3632 | 1.1786 | 1.1912 |

Paired contrasts vs `H3-QAT-4` (`5,000` document-level paired bootstrap resamples):
- `google_w4_qat - h3_qat_4`: **`-0.2683 bpb`** `[-0.2811, -0.2554]`
- `g1_cur1 - h3_qat_4`: **`-0.1322 bpb`** `[-0.1375, -0.1275]`
- `stock_bf16 - h3_qat_4`: **`-0.1112 bpb`** `[-0.1171, -0.1054]`
- `h3_affine_4 - h3_qat_4`: **`-0.1071 bpb`** `[-0.1121, -0.1019]`
- `w4_4 - h3_qat_4`: **`-0.0851 bpb`** `[-0.0895, -0.0811]`

---

## 3. Track 2 — Conditional Worked-Solution Compression (`H3-Affine-4 -> H3-QAT-4 -> G1 v4`)

All three models share the **exact same `5,914,469,108`-byte packed format** (`137` held-out test rows, `190,625` supervised tokens):

| Model | Overall `NLL` | Overall `bpt` | Cond `bpb` | Math `bpt` (`n=53`) | IF `bpt` (`n=35`) | Tool `bpt` (`n=39`) | QA `bpt` (`n=10`) | `Δ bpt` vs `H3-QAT-4` `[95% paired CI]` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **H3-QAT-4** | **0.3217** | **0.4641** | **0.1618** | **0.3115** | **1.1808** | **0.3130** | 1.3424 | `0.0000` (ref) |
| **H3-Affine-4** | 0.3310 | 0.4776 | 0.1665 | 0.3256 | 1.1884 | 0.3278 | 1.3574 | **`+0.0135` `[+0.0120, +0.0149]`** |
| **G1 v4 (Step 75)** | 0.3728 | 0.5378 | 0.1875 | 0.4062 | 1.1822 | 0.3170 | **1.3410** | **`+0.0737` `[+0.0659, +0.0803]`** |

**Causal Interpretation (Double Dissociation):**
1. **Wave D (`H3-Affine-4 -> H3-QAT-4`):** Fixed-affine QAT strictly **improved** conditional worked-solution compression across all 4 categories (`-0.0135 bpt`, CI strictly `< 0`) while incurring an **alignment/post-training tax** on unconditional raw prose (`+0.1071 bpb`).
2. **Wave G (`H3-QAT-4 -> G1 v4`):** 75 steps on curated external teacher prose **improved** unconditional raw prose (`-0.1322 bpb`, even beating Stock BF16!) while selectively **degrading Track 2 math** (`+0.0947 bpt`, `0.3115 -> 0.4062`) with virtually zero change on QA/IF/tool categories (`<= 0.004 bpt`) — directly matching G1's `-14.00 pp` behavioral drop on `dev_math` and supporting the supervision-distribution mismatch mechanism!

---

## 4. Track 3 — Two-Part MDL Frontier (`L_total(M, D) = 8S + D*r`, Coding Cost Only)

- **Undominated Two-Part MDL Frontier on Track 1 Raw Prose:**
  1. **`G1 v4`** (`5.914 GB`, `1.0983 bpb`): optimal coding length for all corpora **`D < 306.44 GiB`**.
  2. **`Google Official W4 QAT`** (`11.514 GB`, `0.9621 bpb`): optimal coding length for all corpora **`D > 306.44 GiB`**.
- **Strictly Dominated on Track 1 Two-Part MDL:** `Stock BF16` (dominated at all `D` by `google_w4_qat` and `g1_cur1`), `W4-4` (dominated by `g1_cur1` and `h3_affine_4`), `H3-Affine-4` (same-size dominated by `g1_cur1`), and `H3-QAT-4` (same-size dominated by `g1_cur1` and `h3_affine_4`).
- **Key Pairwise Break-Even Crossovers (for the flagship `H3-QAT-4` & ablations):**
  - `H3-QAT-4` (`5.914 GB`) beats `Google Official W4 QAT` (`11.514 GB`) below **`155.49 GiB`**, beats `Stock BF16` (`15.993 GB`) below **`675.51 GiB`**, and beats `W4-4` (`6.095 GB`) below **`15.82 GiB`**.
  - `H3-Affine-4` beats `Google Official W4 QAT` below **`258.73 GiB`** and `Stock BF16` below **`18,354.41 GiB`**.
  - `G1 v4` beats `Google Official W4 QAT` below **`306.44 GiB`** and dominates `Stock BF16` everywhere.

---

## 5. Explicit Methodological Boundaries & Limitations

1. **Alignment Tax vs Capability:** All six models are instruction-tuned (`-it`) checkpoints. Unconditional `<bos> + raw prose` `bpb` conflates world-knowledge compression with post-training prior sharpening (hence `Google W4 QAT` < `Stock BF16` and `G1 v4` < `H3-QAT-4` despite `H3-QAT-4` crushing `G1 v4` on Track 2 and downstream reasoning).
2. **Track 2 Style-Alignment Disclosure:** Track 2 uses held-out `shortest_natural_sft` test rows (never trained on, but drawn from the same teacher-style distribution Wave D trained on), so Track 2 reflects both reasoning quality and target-style alignment.
3. **MDL vs Runtime Separation:** Two-part MDL (`8S + D*r`) measures **information-theoretic coding length only**, NOT runtime VRAM, KV-cache capacity, or latency (where P0.3 proved `Google Official W4 QAT` fails with startup OOM at both 12 GiB and 8 GiB allocation caps while `H3-QAT-4` serves both).
4. **No Prequential / RHO-LOSS Claims:** Warm-start training loss curves are not full prequential coding from random init; RHO-LOSS / Rho-1 selection remains future work only.
