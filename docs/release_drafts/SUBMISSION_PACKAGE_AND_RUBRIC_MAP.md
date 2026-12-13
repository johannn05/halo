# EdgeThink — Competition Rubric Map, Compliance Inventory & Public-Facing Material Drafts

> **Status:** Strictly local preparation draft (`final_review: false`, zero public publishing, zero uploads, zero `reference/` access).  
> **Official Cutoff (verified against `halo/competition` tip `f46dfdbb`):** **Sunday, Dec 13, 2026, 11:59 PM PT** (Dec 14, 7:59 AM UTC).  
> **Internal Target:** **Sunday, Dec 13, 2026, 12:00 PM EST** (`14h 59m` safety buffer before cutoff).

---

## 1. Authoritative Competition Requirements & Rubric Mapping

> **Authoritative Rules Verification Note (`halo/competition@f46dfdbb` `README.md`, `AGENTS.md`, `whitecircle.com/halo/competition.md`, `terms.md`):**  
> None of Halo's published authoritative documents specify a numeric `35/25/20/20` point breakdown. Authoritatively, `ft-gemma` and Best-Use partner tracks (`modal`, `baseten`) are judged qualitatively by White Circle and the track's partner against track criteria, plus White Circle's reproducibility reruns (`Dec 14–20`, winners `Dec 21`). Below we map all EdgeThink evidence cleanly onto both the **four working rubric pillars (`35 / 25 / 20 / 20`)** and **every authoritative Halo requirement**.

| Working Rubric Pillar | Weight | Established Evidence (Verified as of 2026-12-12) | Pending Evidence (Owner Publication Only) | Gaps / Required Actions |
|---|---:|---|---|---|
| **1. Objective Result** | 35 pts | • `H3-QAT-4` (`~5.914 GB` / `4.73 GiB` RTX 5070 text-only loaded / `5.97 GiB` RTX PRO 6000 multimodal loaded, unmodified Halo 1.3.0 / vLLM 0.32.0 `Humming+Marlin+INT4 PLE`, B200-verified `99.01%` top-1)<br>• **Final 5-arm sealed 3-decoding-seed math (`8,850/8,850`, `logs/sealed_5arm_summary_sanitized.json`):** `H3-QAT-4` **`70.45%`** strict / **`72.15%`** relaxed (`+9.32 pp` strict `p_holm<0.0018`, `+3.84 pp` relaxed `p_holm=0.0130` vs BF16 `61.13%`/`68.31%`; `+23.79 pp` strict vs Google W4 `46.67%`/`69.83%`; `0.8589 s/strict-correct`) alongside strong `Trained W4-4` (`71.13%`/`73.45%`, `+0.18–0.19 GB`, `0.9237 s/strict`) and post-hoc `Untrained Stock W4-4` (`52.15%`/`67.74%`). Matched `Trained W4-4 vs Untrained Stock W4-4`: Overall-590 3-seed `+18.98 pp [+16.44, +21.64]` strict / `+5.71 pp [+3.79, +7.68]` relaxed (`p_holm_plus_one=0.0024`), Seed-0 paired `+19.322 pp [+15.593, +23.220]` / `+6.780 pp [+3.729, +10.000]` (`p_holm_plus_one=0.0024`); MATH-500 3-seed `+21.73 pp` / `+6.67 pp`, Seed-0 `+20.80 pp` / `+7.20 pp` (`p_holm_plus_one=0.0024`)<br>• **Physical RTX 5070 12 GB deployment (`logs/rtx5070_physical_deployment_report.json`):** `H3-QAT-4` passes `2K/4K/8K` (`4.73 GiB` loaded, `131.64 tok/s` `c=1`, `436.54 tok/s` `c=4`, `32/32` rel, `128/128` parity, `0` CPU offload); Google W4 OOMs at 2K (`24.80 tok/s` 1K eager fallback; `5.31×` cross-config); BF16 OOMs on both<br>• **Paired `Trained W4-8` vs `H3-QAT-4` S2 MMLU-Pro-700 K=1 (`logs/s2_paired_k1_trained_w4_8_vs_h3_qat_4_sanitized.json`):** `428/700 (61.14%)` vs `432/700 (61.71%)` (`-0.57 pp [-3.86, +2.71]`, McNemar `p=0.797102`; neither superiority nor equivalence/non-inferiority claimed)<br>• Independent `Final-300` (`B2`+`B3`), `S1`/`S1-R`, `S2` (3/3 calib), `S4` (3/3 safe-numeric addenda), `S5a`, `V3-A` (`5/5` gates), Option C master, and `18/18` live CLI on RTX PRO 6000 (`24/24` + paired W4-8 + 5-arm complete; `9/9` invariants PASS) | • Phase 2 bounded 1-attempt clean-clone Linux anonymous `reproduce_eval.py --suite math500_public --seed 0` GPU validation (after owner approval) | Preserve standalone vs adaptive separation, preserve original frozen Final-300 gates (`recommended_for_deployment: false`), preserve honest AIME (`38.89% -> 28.89% -> 29.26% -> 27.04%` relaxed) & MMLU-Pro (`-6.58 pp` vs BF16) deficits, never attach Seed-0 p-values to 3-seed estimates, never claim equivalence/non-inferiority from W4-8 or W4-4 contrasts, and frame RTX 5070 strictly as native Halo/vLLM acknowledging GGUF/mobile ecosystems. |
| **2. Writeup** | 25 pts | • 17-section draft (`docs/release_drafts/SCIENTIFIC_WRITEUP_DRAFT.md`) populated with verified Sealed-590, `Final-300`, `S1`/`S1-R`, `S2`, `S4`, `S5a`, `V3-A`, and Option C numbers (`logs/supp_reports_ingestion_audit.json`), strict claims guardrails (`docs/SCIENTIFIC_CLAIMS_AND_WRITEUP_GUARDRAILS.md`), full negative results, `Team lead: @johannn05`, `"Platforms used"` (Modal + Baseten), and all pinned third-party versions | • Populate `5` remaining S2/S4 diagnostic JSONs, Priority 4 physical RTX 5070 results (if authorized & executed), and optional human-validated behavioral section<br>• Publish clean public HF Space or Lovable writeup without filler | Must be public without sign-in, linked in `submission.yaml:writeup`, and linked from X post (`finetune.post`). |
| **3. Usefulness** | 20 pts | • Drop-in native vLLM 0.32.0 checkpoint (`5.91 GB`, `1.74×–1.82×` BF16 throughput, `100%` BFCL native tool syntax compliance vs Google W4 `48.9%` schema collapse on `eval_80`)<br>• Zero-arbitrary-code 9-tool `BasetenSandbox` deterministic verification (`1,199/1,199` live calls across `B1`+`B1-R`, `0` security violations)<br>• Verified anonymous `B0` clean-clone reproduction (`6b1a3f9a`, `60/60` strict, `1.70×` lower median latency) | • Final deployment mode verdicts (`Balanced Core/Verified`, `Deep Core/Verified`)<br>• Interactive HF Space demonstration showing Fast/Balanced/Deep/Verified modes | Confirm `Baseten` & `Modal` disclosures in `submission.yaml:partner.used` and writeup `"Platforms used"` match exact reconciled spend. |
| **4. Data & Evaluation** | 20 pts | • 25 owner-run 5-level contamination scans (`0` genuine duplicates; `3` `near_duplicate` adjudicated `template_similarity`) + LOO gate impossibility proofs<br>• Pre-reveal frozen `Final-300` (`a91d4319`), 38-family clustered + 240-root paired bootstrap with procedure-derived Holm bounds, 500-seed matched-random controls<br>• Blinded 200-trace behavioral pilot (`κ = 0.7537` ITT / `0.9003` parsed) + 30-item human check packet (`00ebb26c...`) | • Owner-isolated `Final-300` generation & offline scoring<br>• Owner 30-item human behavioral review + agreement scoring<br>• `trufflehog:3.88.25`-verified trajectory archive | **CRITICAL BLOCKER:** Confirm with organizers whether `--mode pointer` suffices for `finetune.dataset` ("FULL training dataset") or switch permissive/MIT rows to full text where cleared. |

---

## 2. Mandatory Compliance Blockers Before `final_review: true`

| # | Blocker / Requirement | Current Status | Exact Owner / Agent Action Required |
|---:|---|---|---|
| 1 | **`competition/submission.yaml` & `competition/SUBMISSION.md` fields** | Empty: `run.command`, `run.minutes`, `result.*`, `finetune.{checkpoint,command,dataset,eval_command,eval_data,post}`, `trajectories`, `builds_on`, `writeup`, `artifacts`. `final_review: false`. | Fill atomically once Final-300, public writeup, trajectories, and X post exist; keep `submission.yaml` key parity (`0` diff vs `FETCH_HEAD`) and `SUBMISSION.md` `<= 1` page with matching numbers only; confirm exact `builds_on` list with owner. |
| 2 | **Public fork branch cleanliness & branch parity (`AGENTS.md:213`)** | `SUBMISSION.md:14` lists `work`, while public fork has `b0-repro` (`ee542e98`). Raw private `work` history has `62.44 MB` added and `51` deleted `logs/` blobs (`11` with local Windows paths). | Never push raw `work` history to `public`. Build final sanitized submission branch directly from `base_commit e4048dd7...` (`< 15 MB`, `0` deleted logs, `0` Windows paths, `0` secrets), align branch name in `SUBMISSION.md`, push to both `origin` (private) and `public` (fork) ONLY on owner sign-off. |
| 3 | **Pointer-mode vs. "FULL training dataset" (`submission.yaml:109`)** | Public `johannn05/edgethink-gemma4-e4b-datasets@a7af9386` is `--mode pointer` (DeepScaleR & OpenR1 prompts replaced by SHA-256 pointers). | Confirm with organizers (`halo@whitecircle.ai`) OR verify owner rights decision on MIT-licensed `DeepScaleR` prompts so `finetune.dataset` is unambiguously compliant; ensure `finetune.eval_command` points to a direct-text eval file (`eval/style_controlled_math_60.jsonl` or `eval/cal72_dev.jsonl`, NOT pointer-only `eval/dev_math.jsonl`). |
| 4 | **Trajectories (`> 10 MB` -> Public HF URL)** | Sanitized staging (`..\edgethink_trajectories_sanitized_staging`, `136.30 MB`, `21` sessions, `57,523` redactions, `40` `sealed_guard`). `official_trufflehog_verified: false`; late Dec 10+ sessions not yet added. | Re-run `prepare_trajectories.py`, confirm `claude_f64ff048-645c-47`, run pinned Docker `trufflesecurity/trufflehog:3.88.25` `:ro` scan, complete owner review of `40` `sealed_guard` + `13` `secrets` redactions, compress `trajectories/` only, verify `< 95 GB` HF storage, upload to public HF on owner sign-off; confirm Claude Code `cleanupPeriodDays != 0`. |
| 5 | **Public Writeup (HF Space or Lovable) + X Post** | Local drafts only; unpublished. | Publish writeup without login wall (with `Team lead: @johannn05` & `"Platforms used"`), post X thread linking writeup, record URLs in `writeup` and `finetune.post`. |
| 6 | **HF Storage Guard (`93.045 GB / 95.0 GB` post-Option C)** | `28` verified redundant historical tarballs (`0.7316 GB`) deleted (`logs/hf_storage_cleanup_audit_20261211.json`); `1` unmatched skipped. Post-Option C live storage: `69.2343 GB` bucket (`< 82.5 GB`) + `23.8107 GB` repos = **`93.0450 GB`** (`1.9550 GB` headroom, `0` active jobs; zero model weights uploaded by Option C). | Paid research permanently frozen; verify live storage before compressed trajectory upload (`~0.03–0.06 GB`). Zero unapproved deletions. |

---

## 3. Public-Facing Material Drafts (Strictly Local — Do NOT Publish Yet)

### A. Hugging Face Space / Project Website Structure (`EdgeThink Interactive Report & Demo`)
- **Tab 1 — Executive Summary & Interactive Pareto Explorer:** Hero metrics card (`5.91 GB` / `5.97 GiB`, `+9.32 pp` strict / `+3.84 pp` relaxed vs Stock BF16 on sealed 590, `0.8589 s/strict-correct`, strict 12 GiB fit), interactive Accuracy vs. Memory / GPU-s Pareto chart toggle (`Standalone` vs `EdgeThink Core` vs `EdgeThink Verified`, strictly labeled measured vs replay-estimated).
- **Tab 2 — Where the Bits Go (Architecture & Ablations):** Visual precision map of Gemma-4-E4B-it (`84` INT3 Humming gate/up + `174` INT4 Marlin attn/down + INT4 PLE + `1,818` stock tensors), B200 & RTX PRO 6000 parity cards, and Honest Negative Results accordion (`G1 v4`, `G0 v5`, `Uniform W3`, `Original B1`, `Item C` style confounding, `GI-1` pure-length null).
- **Tab 3 — Live / Pre-Recorded Mode Walkthrough Demo:** Side-by-side interactive trace viewer comparing **Fast Standalone**, **Balanced Core**, **Balanced Verified**, and **Deep Verified** on illustrative non-hidden STEM/math/IF/tool examples (see Section 4 below).
- **Tab 4 — Full Scientific Writeup & Reproducibility:** Complete 17-section report, `"Platforms used"` (Modal + Baseten), exact anonymous `reproduce_eval.py` command, pinned artifact SHA-256 table, and `Team lead: @johannn05`.

### B. Walkthrough Video Storyboard (`3 min 45 sec` Target — Crisp, Technical, Zero Filler)
| Segment | Time | Visual | Narration / Key Verified Point |
|---|---:|---|---|
| **1. Hook & Problem** | `0:00–0:35` | Memory bar chart: Stock BF16 `15.99 GB` & Google W4 `11.51 GB` OOMing at 12 GiB vs `H3-QAT-4` `5.91 GB` (`11,887 MiB` peak) | Why naive 3-bit collapses and why leaving PLE in BF16 leaves Google's W4 QAT too large for 12 GiB budgets. |
| **2. Architecture & Halo 1.3.0 Training** | `0:35–1:20` | Mermaid architecture diagram (`84` INT3 Humming + `174` INT4 Marlin + INT4 PLE) + Halo 1.3.0 SFT lineage | Native unmodified Halo 1.3.0 training (`600` steps) + unmodified vLLM 0.32.0 kernels, verified on RTX PRO 6000 & Modal B200 (`99.01%` top-1). |
| **3. Sealed Standalone Proof** | `1:20–2:05` | 4-arm sealed `MATH-500` + `AIME 24–26` table (`7,080` completions) + honest AIME callout | `+9.32 pp` strict / `+3.84 pp` relaxed vs BF16, `+23.79 pp` strict vs Google W4, `0.8589 s/strict-correct`, plus candid AIME truncation tradeoff. |
| **4. Adaptive Core & Baseten Verification** | `2:05–3:05` | Live/recorded trace of Fast → Balanced Core → Balanced Verified catching an arithmetic error via allowlisted `BasetenSandbox` | Zero test-time cloud LLM, zero arbitrary code; `Final-300` `88.00% -> 93.00% BV -> 95.33% DV` (`+6.67 pp`, `p_holm=0.0128`), `S1` live `95.42%` (`-52.2%` tok / `-69.2%` p50 lat vs K3), `V3-A` `14/227 -> 0/291` false confirmations on fresh 120-item validation. |
| **5. Negative Results & Anonymous Repro** | `3:05–3:45` | Terminal recording of `B0` anonymous repro (`HF_TOKEN` unset -> `60/60`, `1.70×` faster latency) + links | Honest negative findings (`G1`, `B1`, `GI-1` length null) + one-command credential-free reproduction. |

### C. Interactive Demonstration Concept (Illustrative Examples Only — ZERO Hidden Eval Items!)
- **Strict Separation Banner:** Every demo tab explicitly displays: *"Illustrative public examples for interactive demonstration only — NOT drawn from sealed MATH-500/AIME, Final-300, or GI-2 holdouts. Independent quantitative metrics are reported in the Benchmark Tables tab."*
- **5 Concrete Showcase Panels:**
  1. **Memory & Serving Envelope Comparison:** Live/recorded `nvidia-smi` & vLLM log comparison (`H3-QAT-4` `5.97 GiB` loaded / `187,848` KV tokens under `12 GiB` cap vs `Google W4 QAT` `11.08 GiB` OOM & `Stock BF16` `15.65 GiB` OOM).
  2. **Fast Standalone vs. Fast Core (Instruction/Tool Repair):** Original public IFEval/tool prompt where `Fast Core` catches a prompt-visible constraint violation and repairs it cleanly in 1 retry.
  3. **Balanced Core (Own-Model Adaptive Escalation):** Original public multi-step math prompt where a long/uncertain `c0` triggers escalation (`K=1 -> 2 -> 3`) and majority selection recovers the right answer.
  4. **Balanced Verified (Bounded Deterministic `BasetenSandbox` STEM Check):** Original illustrative RC-circuit or Ideal-Gas / Carnot thermodynamics problem (NOT from `Final-300`) showing `c0` arithmetic slip -> `_BASETEN_FIXED_RUNNER` `verify_substitution` falsifies `c0` -> escalates to `c1` -> `final_answer_sufficient` confirmation stops immediately at `K=2`.
  5. **Deep Verified (K=5 Pool + Verifier Elimination):** Illustrative multi-step combinatorics/number-theory example showing candidate clustering, falsification elimination, and zero self-critique overhead.

### D. Architecture & System Flow Diagrams (Mermaid)

```mermaid
flowchart LR
    A["Stock Gemma-4-E4B-it (15.99 GB BF16)"] --> B["Stage 1: Halo 1.3.0 W4 SFT (350 steps, shortest_natural_sft)"]
    B --> C["Wave C: Activation-Weighted Fixed-Affine W3 PTQ (172 cal rows)"]
    C --> D["Stage 2: Wave D Hybrid QAT (250 steps, 84 fixed INT3 + 174 live INT4)"]
    D --> E["Native Export: H3-QAT-4 (5.91 GB / 5.97 GiB, Humming + Marlin + INT4 PLE)"]
    E --> F["Standalone Eval (ft-gemma: Sealed 590, B0, Final-300 B2)"]
    E --> G["Companion EdgeThink Core / Verified (Frozen B1-R v2 Controller + 9-Tool BasetenSandbox)"]
```

```mermaid
flowchart TD
    P["Blind Prompt (Zero Gold)"] --> C0["Generate Completed c0 (H3-QAT-4, seed=0)"]
    C0 --> D{"Domain?"}
    D -->|"IFEval / Tool"| SR["Prompt-Visible Structural Check"]
    SR -->|"Pass"| OUT["Return c0"]
    SR -->|"Violation"| R1["Max 1 Repair Retry (seed=777, <=2048 tok)"] --> OUT
    D -->|"Math / STEM"| V0["Optional Blind 9-Tool BasetenSandbox Check (Verified Mode)"]
    V0 -->|"final_answer_sufficient"| OUT
    V0 -->|"falsified OR truncated/invalid/long>=3532"| C1["Escalate: Generate c1 (seed=1009)"]
    C1 --> V1["Check c1 (Verified Mode)"]
    V1 -->|"final_answer_sufficient"| OUT
    V1 -->|"Disagree OR invalid OR c0 falsified"| C2["Escalate: Generate c2 (seed=2018)"] --> SEL["Frozen Majority Selector (Final Conf > Partial +0.35 > Majority)"] --> OUT
```

### E. Draft X Announcement (Placeholder Metrics Only — Do NOT Post Until Final Authorization!)
> Built **EdgeThink (`H3-QAT-4`)** for the White Circle Halo Competition (`ft-gemma`, plus Modal & Baseten): compressing `google/gemma-4-E4B-it` from 16.0 GB BF16 down to **5.91 GB** (5.97 GiB loaded) on unmodified Halo 1.3.0 + vLLM 0.32.0 (INT3 Humming gate/up + INT4 Marlin attn/down + INT4 PLE, B200-verified).
>
> On 3-seed sealed `MATH-500` + `AIME 2024–2026` (7,080 completions): **70.45% strict / 72.15% relaxed** (+9.32 pp strict / +3.84 pp relaxed vs Stock BF16; +23.79 pp strict vs Google's 11.5 GB W4 QAT; best E2E GPU-s/correct at 0.86 s) — alongside honest hard-AIME truncation tradeoffs and negative results.
>
> Plus strictly own-model adaptive routing + zero-arbitrary-code 9-tool `BasetenSandbox` verification: on untouched `Final-300` (`88.00%` standalone → `93.00%` Balanced Verified → `95.33%` Deep Verified, `+6.67 pp`, `p_holm=0.0128`), live conditional `S1` (`95.42%`, `-52.2%` tokens & `-69.2%` p50 latency vs fixed K=3), and targeted `V3-A` verification (`0/291` false confirmations on fresh 120-item validation, alongside candid `MMLU-Pro -6.58 pp` and closed-batch straggler limits).
>
> Full writeup, code, weights & 1-command anonymous repro: `[PENDING PUBLIC WRITEUP URL]`

---

## 4. `competition/submission.yaml` & `competition/SUBMISSION.md` Remaining-Field Checklist

- **`run.command` / `finetune.eval_command`:** Pin verified `B0` anonymous `reproduce_eval.py` command using final public commit SHA (`johannn05/halo@<FINAL_PUBLIC_SHA>`), public model revision (`eaad65b6...`), and direct-text public eval file (`eval/style_controlled_math_60.jsonl` or `eval/cal72_dev.jsonl`, `minutes: 8`).
- **`result.*`:** Populate strictly from verified 3-seed sealed 4-arm standalone `MATH-500` + `AIME 2024–2026` (`baseline: 61.13`, `value: 70.45`, `repeats: 3`, `seed: 0`, `points:` including Overall-590 strict & relaxed, MATH-500 strict & relaxed, AIME 24–26 strict & relaxed — reporting the `-4.07 pp` strict / `-11.85 pp` relaxed AIME slowdowns verbatim!).
- **`finetune.checkpoint` / `dataset` / `command` / `eval_data` / `post`:** Populate public HF URLs (`johannn05/edgethink-gemma4-e4b-h3-qat-4`, `johannn05/edgethink-gemma4-e4b-datasets`), exact Halo 1.3.0 training command, and X post URL once live.
- **`partner.used` / `url` / `video`:** Update exact settled Modal & Baseten spend/counts; add HF Space writeup/demo URL & walkthrough video URL.
- **`trajectories` / `builds_on` / `writeup` / `artifacts` / `final_review`:** Populate ONLY after owner signs off on `trufflehog:3.88.25`-verified public trajectory URL, explicit `builds_on` list, published writeup URL, staged log artifacts (`git add -f`), and final submission push.
