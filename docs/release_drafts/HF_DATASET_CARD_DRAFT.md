---
license: other
license_name: mixed-upstream-with-gemma-tou
tags:
  - white-circle-halo-competition
  - gemma4
  - sft
  - qat
  - math
  - instruction-following
  - tool-use
  - edgethink
---

# EdgeThink — `H3-QAT-4` Training & Non-Sealed Evaluation Datasets

> **Competition Notice:** This dataset package was prepared **for the White Circle Halo Competition (`ft-gemma` track)** accompanying the formally frozen standalone flagship **`H3-QAT-4`** (`83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`).
> **Status:** Local pre-publication draft — DO NOT PUBLISH until owner confirms upstream redistribution vs. hash-verified pointer mode.

## Dataset Overview

1. **`shortest_natural_sft` (Primary Training Corpus for Frozen Flagship `H3-QAT-4`):**
   - `4,612` training rows + `137` held-out validation rows (`172` separate calibration rows used for Wave C fixed-affine W3 PTQ grid search).
   - Assistant targets were generated locally inside Halo/vLLM containers: `3,193` non-math training rows (`Tulu-3`, `Hermes`, `UltraChat`) + `137` held-out test rows from stock `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, and `1,419` math training completions from `Pilot B1 step 600` (GRPO round-1 rollouts, `groups.jsonl` SHA-256 `6b8b6eaf...`), selecting the shortest verified natural-length response per prompt in native Gemma-4 `<|channel>thought` format.
   - **Strictly Excluded:** `0` Baseten Model API outputs (Baseten APIs were never used for training targets; Baseten is used strictly for deterministic `BasetenSandbox` tool execution and offline behavioral error auditing); `795` NuminaMath human solutions remain permanently quarantined and excluded.
2. **Non-Sealed Development & Companion Evaluation Suites:**
   - **Frozen 710** development retention suites (`dev_math` 150, `MMLU-Pro` non-math 240, `IFEval` 160, `BFCL` tool-use 160). *Selection-bias disclosure: Frozen 710 was used across iterative development screening and reflects adaptive selection bias.*
   - **`validation_160_v2`** (`80` OpenR1 math + `80` Nemotron-Science quantitative STEM; evaluation-only, never in `H3-QAT-4` training).
   - **`eval_80_tasks`** (Verified Solver deterministic tool-use benchmark) and **`style_controlled_math_60`** (`60` independent math derivations with `20` paired style variants for predictive likelihood).
   - **Sealed evaluation benchmarks (`MATH-500`, `AIME 2024–2026`) are NEVER included in this dataset release.**

## Upstream Source Provenance, Licensing & Redistribution-vs-Pointer Resolution

| Component | Upstream Source & Pinned Revision | Declared License | Redistribution vs. Hash-Verified Pointer Resolution |
|---|---|---|---|
| Assistant Targets (`H3-QAT-4` training: `3,193` non-math + `137` test from stock `google/gemma-4-E4B-it@4ecc2ba6`; `1,419` math from `Pilot B1 step 600`) | `google/gemma-4-E4B-it` (`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`) + local `Pilot B1 step 600` rollouts | **Apache 2.0** (observed Hub license; verify live & honor Gemma Terms of Use where applicable) | Direct redistribution of locally generated model outputs permitted with upstream model license & notice. |
| Math Prompts (`shortest_natural_sft` `1,419` train, `dev_math` `150`) | `agentica-org/DeepScaleR-Preview-Dataset` (`b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29`) | **MIT** (upstream card; mixed historical competition-problem provenance) | **Primary:** Public HF release with MIT notice & third-party competition-problem provenance caveat (owner-accepted consistent rights standard; not independent legal certification). **Fallback if third-party prompt text is withheld:** deterministic hash-verified pointer builder (`scripts/edgethink/sft_efficiency_data.py` + `manifests/dataset_splits_sha256.json`) reconstructing exact rows from pinned revision `b6ae8c60...` *(note: Competition Terms §4.2 / `AGENTS.md` expect public HF datasets; confirm with organizers before using pointer-only substitution)*. |
| Instruction-Following Prompts (`951` train) | `allenai/tulu-3-sft-personas-instruction-following` (`fe0c7d35`) | **ODC-By 1.0** (`https://opendatacommons.org/licenses/by/1-0/`) | Direct public redistribution permitted with ODC-By 1.0 attribution notice. |
| Tool-Use Prompts (`1,432` train) | `NousResearch/hermes-function-calling-v1` (`dae3e1d2`) | **Apache 2.0** | Direct public redistribution permitted with Apache 2.0 notice. |
| General QA Prompts (`810` train) | `HuggingFaceH4/ultrachat_200k` (`8049631c`) | **MIT** | Direct public redistribution permitted with MIT notice. |
| STEM Eval Suites (`validation_160_v2`, `eval_80` — **NOT in `H3-QAT-4` training**) | `nvidia/Nemotron-Science-v1` (`8c656d058a5646c5a9af8c1902e645d0fc087eef`) | **CC BY 4.0** (`https://creativecommons.org/licenses/by/4.0/`) | Direct public redistribution permitted with required notice: *"Nemotron-Science-v1, NVIDIA, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Modifications: subset filtering, answer normalization, and prompt formatting into evaluation items."* |
| OpenR1 Math Eval (`validation_160_v2` — **NOT in `H3-QAT-4` training**) | `open-r1/OpenR1-Math-220k` (`e4e141ec9dea9f8326f4d347be56105859b2bd68`) | **Apache 2.0** (compilation; upstream `AI-MO/NuminaMath-1.5` problem statements) | Publish pointer + SHA-256 reconstruction manifest (`artifacts/wave_g2/validation_160_v2.jsonl`) or full text per owner rights decision; `795` NuminaMath human solutions permanently quarantined. |

## Contamination Audit & Non-Overclaiming Disclosure

All training, replay, calibration, and held-out bundles (`h3_sft_train_4612`, `h3_cal172_and_test137`, `g1_v4_1200`, `g0_v4_1200`, `g0_v5_1200`) were scanned by the project owner against `MATH-500` (`500`), `AIME 2024–2026` (`90`), and isolated `dev_math` (`150`) across all 5 matching methods (`exact`, `normalized`, `fuzzy_13gram`, `near_duplicate`, `structural`; 25 total runs):
- `0` exact, normalized, fuzzy-13gram, or structural overlaps across all 25 runs.
- `3` automated `near_duplicate` flags (`2` unique pairs) were adjudicated by the owner (`logs/historical_audit/owner_adjudication_sanitized.json`, SHA-256 `2d2ae878...`) as **`template_similarity`** (`same_answer_or_isomorphic: "no"`, `0` genuine duplicates, `0` unresolved).
- **Non-overclaiming limitation:** Automated five-level decontamination and pair adjudication reduce direct benchmark leakage risk, **but do not constitute proof of universal absence of pretraining overlap, deep semantic paraphrases, or zero overfitting on public benchmarks**.
