# S3, S4, and S6 Supplementary Preparation Plan (Prepared Only — NOT Launched)

> **Authorization Status:** **PREPARED ONLY — ZERO JOBS LAUNCHED, ZERO CREDITS SPENT.** Every experiment below requires explicit owner authorization after S1, S2, and S5a settle (and for S6, after completion and reliability audit of the owner's 30-item blinded human review).

## 1. S3 — Additional Final-300 Inference Seeds (Seeds 1 & 2)

- **Epistemic Classification:** **Stochastic robustness replication on the SAME 300-item population**, NOT new independent datasets and NOT pooled as 900 independent questions.
- **Purpose:** Quantify seed-to-seed variance of standalone accuracy, adaptive recovery (`balanced_core`, `balanced_verified`, `deep_verified`), and false-confirmation stability on `H3-QAT-4`, `Google W4 QAT`, and `Stock BF16` using the exact frozen B1-R v2 policies and frozen deterministic verifier.
- **Design:**
  - Models: `h3_qat_4`, `google_w4_qat`, `stock_bf16` (3 parallel RTX PRO 6000 jobs, `--attempts 1`).
  - Seeds: Inference seeds `1` and `2` (offsetting base candidate seeds to `{10001..10005}` and `{20001..20005}`, keeping exact sampling `temperature=1.0, top_p=0.95, top_k=64`).
  - Dataset: Reuses already-staged blind `plan_b_20261210/b2/_inputs/final300_inference_blind.jsonl` (`b1b931d9...`). Zero gold in inference containers.
  - Expected Cost / Hard Cap: **`$3.63` expected / `$5.23` hard HF cap** (`35m + 38m + 41m = 114m` max -> `$5.225 <= $5.23`) + **`$0.06` Baseten Sandbox cap** (`$0.02/model`).
  - Projected Storage: `~32 MB` total (well inside `< 95.0 GB` guard).
  - Wall-Clock Time: `~26–32 min` parallel.
- **Recommendation Priority:** **Medium-Low** (execute only if budget & time comfortably remain after S4 or if S1 shows tight confidence margins; S4 provides strictly higher new-capability evidence than additional seeds on Final-300).

## 2. S4 — Independently Isolated 200-Question Advanced Mathematical Reasoning Holdout

- **Epistemic Classification:** Independent non-overlapping advanced mathematical reasoning benchmark (strictly disjoint from Final-300, Cal-72, Frozen 710, sealed AIME 24–26, and all 7,701 scanned project train+dev texts; does NOT claim protection against unknown upstream `google/gemma-4-E4B-it` pretraining exposure).
- **Purpose:** Test whether frozen `H3-QAT-4` has genuine recoverable multi-candidate headroom on substantially harder olympiad/university mathematics than Final-300 (where H3 standalone already hit 87% math roots and BF16/Google W4 reached 98–99% under Deep Verified), without tuning on or contaminating sealed AIME 24–26 (`n=90`, preserved verbatim with all its sample-size limitations).
- **Deterministic Source Design (`200` items, preregistered seed `20261212400`):**
  - `120` items from pinned `KbsdJames/Omni-MATH` (difficulty tier `>= 5.0`, deterministic stratified sampling across subfields: algebra, number theory, combinatorics, geometry, precalculus/calculus; numeric/exact-expression grader compatible).
  - `50` items from pre-2024 `AIME 1983–2023` (strictly year `<= 2023`, 100% disjoint from sealed AIME 2024–2026).
  - `30` items from `TIGER-Lab/TheoremQA` (mathematics subset with unambiguous numeric/exact-form answers).
  - Screening: Exact, normalized, 13-gram fuzzy, and structural overlap checks against all project SFT sources (`h3_sft_train_source_texts.jsonl`), Frozen 710, Cal-72, Eval-80, Val-160, and Final-300 templates. Separated into outside-git `..\edgethink_s4_advmath_blind\` and `..\edgethink_s4_advmath_owner\`.
- **Evaluation Protocol:**
  - Models: `h3_qat_4`, `google_w4_qat`, `stock_bf16` (3 parallel RTX PRO 6000 jobs, `--attempts 1`).
  - Pool: Full `K=5` candidate pool (`200 × 5 × 3 = 3,000` completions) at `max_tokens=8192`, collecting compact option/answer-span logprobs + length/format telemetry.
  - Comparators: Standalone `K=1`, `K=3` majority, `K=5` majority, shortest-valid, confidence-weighted `K=5`, `K`-matched & token-matched 500-seed random controls, and `pass@3` / `pass@5` oracle headroom decomposition (fixed `n=200` denominator).
  - Expected Cost / Hard Cap: **`$4.96` expected / `$7.11` hard HF cap** (`46m + 51m + 58m = 155m` max -> `$7.104 <= $7.11`), `$0.00` Sandbox.
  - Projected Storage: `~18 MB` total.
  - Wall-Clock Time: `~32–42 min` parallel.
- **Recommendation Priority:** **HIGH (Top post-S1/S2/S5a HF candidate)** — directly resolves the central question of whether H3's compressed checkpoint retains recoverable headroom on hard out-of-distribution mathematics where Final-300 approaches ceiling!

## 3. S6 — Human-Validated Behavioral Error Audit (Baseten Model API Credits ONLY)

- **Funding Source:** Separate Baseten Model API credit balance (`~$98.48` reported remaining; **`$0.00` HF expenditure**).
- **Mandatory Pre-Launch Gates (ALL Must Pass Before Any Paid Scaling):**
  1. Owner completes the blinded 30-item human review (`human_check_review.py`) strictly blind to model identity, quantization, automated labels, and benchmark outcomes where required.
  2. Owner locks annotations and scores agreement.
  3. Reliability evaluation goes beyond aggregate Cohen's kappa (`> 0.75` alone is **INSUFFICIENT**): must inspect class-specific kappa/F1, 95% CIs, actual class overlap counts, ambiguous/unparseable rates, first-error localization accuracy, and systematic auditor bias across models/lengths.
  4. Privacy & data-transmission verification confirms **zero** sealed gold answers, **zero** private coding-agent trajectories, **zero** restricted/proprietary material sent to external APIs, and **zero** test-time assistance to any evaluated model.
  5. Explicit owner authorization of the chosen tier.
- **Exact Owner Handoff Commands (Blinded 30-Item Human Review):**
  ```powershell
  # 1A. Launch blinded localhost-only web review UI (binds strictly to 127.0.0.1:8765)
  python scripts/edgethink/human_check_review.py --ui web --port 8765 --reviewer "@johannn05"

  # 1B. (Alternative) Launch blinded terminal CLI review UI
  python scripts/edgethink/human_check_review.py --ui cli --reviewer "@johannn05"

  # 2. Check completion progress at any time (zero auditor reveal)
  python scripts/edgethink/human_check_review.py --status

  # 3. Lock human annotations once 30/30 are complete (writes immutable SHA-256 lock file)
  python scripts/edgethink/human_check_review.py --lock

  # 4. Score locked human annotations vs Flash/Pro AFTER lock ($0.00, zero API calls)
  python scripts/edgethink/mechanistic_error_audit.py --score-human-check
  ```
- **Costed Baseten Model API Scaling Options (Reverify live pricing before execution):**
  | Option | Scope | Estimated Baseten Model API USD | Hard Cap | Scientific Value |
  |---|---|---:|---:|---|
  | **S6-A (Math Audit)** | Archived non-sealed/permitted math trajectories across H3, BF16, Google W4, W4-4 | ~$7.10 | $9.00 | Contrasts arithmetic vs. algebraic, setup, logic, repetition, truncation, self-correction across 4 models |
  | **S6-B (Expanded w/ Validation)** | S6-A + double-pass calibration & cross-model validation subset | ~$8.53 | $11.00 | Adds inter-run stability and length/difficulty-controlled behavioral taxonomy |
  | **S6-C (Full Multidomain Archive)** | Math + STEM + MMLU-Pro + IF/tool behavioral trajectories | ~$17.35 | $22.00 | Directly compares quantitative STEM vs. factual/non-STEM failure modes across all models |
- **Mandatory Confounder Controls & Claim Discipline:** All behavioral regressions/tables must adjust for response length, truncation/censoring, item difficulty, self-corrected intermediate errors, no-error trajectories, annotation uncertainty, and training-lineage confounding (`H3-QAT-4` vs stock `BF16`/Google W4). Observations are strictly **behavioral trajectory evidence**, NEVER claimed as proven internal mechanistic causality.

## 4. Budget Headroom Check (After Settling S1 + S2 + S5a)

- Pre-campaign non-protected HF development balance: `~$35.23` (`$20.00` protected reserve strictly untouched).
- Worst-case S1 + S2 + S5a hard caps: `$16.96` HF (expected `~$11.68` HF).
- Expected remaining non-protected HF after tonight's campaign: **`~$23.55`** (worst-case floor `~$18.27`).
- Running **S4 (`$4.96` exp / `$7.11` cap)** leaves **`~$16.44–$18.59`** non-protected HF untouched (+ `$20.00` protected reserve), while **S6-B (`~$8.53`)** draws strictly from Baseten Model API (`~$98.48`), leaving `$0.00` personal/Modal/reserve spend!
