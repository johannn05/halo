---
# DRAFT ONLY — DO NOT PUBLISH WITHOUT EXPLICIT OWNER LEGAL CLEARANCE AND AUTHORIZATION
license: other
license_name: mixed-apache-2.0-cc-by-4.0-mit-odc-by-gemma-terms
license_link: https://ai.google.dev/gemma/terms
task_categories:
  - text-generation
language:
  - en
tags:
  - white-circle-halo-competition
  - gemma-4
  - quantization-aware-training
  - stem-reasoning
  - draft-unpublished
pretty_name: EdgeThink Wave G-Curated v3 (DRAFT — Unpublished)
---

# EdgeThink Wave G-Curated v3 — Local Dataset Card Draft

> **STATUS: LOCAL DRAFT — NOT PUBLISHED.** Do not upload this dataset or card to Hugging Face without explicit owner legal clearance on upstream `AI-MO/NuminaMath-1.5` problem statements and explicit publication authorization.

This dataset was prepared for the **White Circle Halo Competition** (`ft-gemma` track, base model `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, framework `whitecircle/halo` 1.3.0).

## Dataset Summary

`g1_dataset_v3` is a 1,200-row, 150-step (effective batch size 8, 1 exact epoch) supervised fine-tuning dataset designed to test whether verified worked STEM and mathematical reasoning traces improve hybrid W3/W4 quantization-aware trained `google/gemma-4-E4B-it` (`H3-QAT-4`) while preserving general instruction-following, tool-calling, and QA capabilities via retention replay.

### Registered Artifact Identities

| Artifact | Path (Local) | SHA-256 |
|---|---|---|
| Halo Arrow/JSONL Dataset | `artifacts/wave_g_curated/g1_dataset_v3/` | `1613dfab87e0e0d150a2c1815cd32243b89c3b42b22e259dae5c25cc0ca9dad5` |
| Messages JSONL | `artifacts/wave_g_curated/g1_training_rows_v3.jsonl` | `7a84f09a1a30d788a42db9ae0e1e463ae2469f65d998db46b607bb0a04964d15` |
| Row ID-to-Text Hash Map | `artifacts/wave_g_curated/id_text_map_v3.jsonl` | `c07f57c85b45052d76a2bb55e26c6908d65ba91c270a7529712ded04a393de1c` |
| Owner Sealed Contamination Report | `logs/wave_g_curated/sealed_g1_training_rows_v3.json` | `2f24ca48eb9ffdae8bde2bdc705e133451bda04adf3e6e9fba64c089bbfd4ce6` |

### Composition (1,200 Rows; 1,195,876 Supervised Tokens)

| Component | Rows | Supervised Tokens | Token Share | Source |
|---|---:|---:|---:|---|
| Mathematics | 221 | 506,716 | 42.37% | DeepSeek-R1 verified traces via `open-r1/OpenR1-Math-220k@e4e141ec` (`olympiads`: 188, `cn_contest`: 31, `number_theory`: 2) |
| Chemistry | 243 | 244,351 | 20.43% | GPT-OSS-120B solutions via `nvidia/Nemotron-Science-v1@8c656d05` (`RQA`: 82, `MCQ`: 161), independently answer-verified |
| Physics | 81 | 62,081 | 5.19% | GPT-OSS-120B solutions via `nvidia/Nemotron-Science-v1@8c656d05` (`MCQ`: 81), independently answer-verified |
| Retention Replay | 655 | 382,728 | 32.00% | `shortest_natural_sft` (`hermes-function-calling-v1`: 294, `tulu-3-personas-IF`: 199 incl. 1 repeat, `ultrachat_200k`: 162) with `google/gemma-4-E4B-it` teacher targets |
| **Total** | **1,200** | **1,195,876** | **100.00%** | — |

## Integrity, Contamination Control, and Disclosures

1. **Sealed Contamination Gate — PASSED:** Checked by the project owner against `43,555` reference texts across sealed benchmarks (MATH-500, AIME 2024–2026), development splits (`dev_math`), and prior training corpora: `1,200/1,200` retained, `0` exclusions, `0` overlaps across exact, normalized, fuzzy 13-gram, near-duplicate, and structural matching, `0` extraction failures. (This verifies zero detected overlap against scanned corpora under registered matching procedures; it is not a complete historical training-lineage audit.)
2. **Intentional Repeated Replay Row:** After excluding `wave_g_curated/openr1_math/0836b0b5-da89-5d8a-8d51-3441f02cd1a7` from v2, one previously cleared replay row (`instruction_following/personas_IF_3ayk37m848lpdbmdbsoqlvk4/off`) was deterministically repeated once as `#repeat1` to preserve the exact 1,200-row / 150-step training budget.
3. **Quarantined Material Excluded:** `0` NuminaMath-1.5 human solutions are included (`981` raw / `795` post-decontamination rows remain quarantined locally). `0` Baseten API response tokens appear in any target (`provenance.api_generated_target: false`, verified by 20-word shingle leak detector).
4. **Known Limitations:**
   - Contains `545` new supervision rows (documented owner-accepted deviation from the original `600`-new-row operational target).
   - Under the `3,500`-token mathematics cap, the retained OpenR1 math rows skew toward easier items (high DeepSeek-R1 pass fraction) with relatively verbose reasoning traces.
   - `20`-item stratified human quality audit (`artifacts/wave_g_curated/audit_20.jsonl`) is mandatory before training authorization.

## Licensing, Attribution, and Modification Notice

See [WAVE_G_CURATED_SOURCE_ELIGIBILITY.md](WAVE_G_CURATED_SOURCE_ELIGIBILITY.md) for the complete source-by-source legal matrix and pointer/hash reconstruction details.

- **OpenR1-Math-220k** (`open-r1/OpenR1-Math-220k@e4e141ec`): Apache-2.0 compilation card; DeepSeek-R1 traces under MIT License; upstream problem statements from `AI-MO/NuminaMath-1.5` (**third-party statement rights require owner clearance prior to public text release**). Modified by filtering, standardized boxed-answer prompt suffix, Gemma-4 channel splitting, and conclusion verification.
- **Nemotron-Science-v1** (`nvidia/Nemotron-Science-v1@8c656d05`): *"Nemotron-Science-v1, NVIDIA, CC BY 4.0"* (`https://creativecommons.org/licenses/by/4.0/`), GPT-OSS-120B (Apache-2.0) solutions. Modified by replacing prompt instructions with EdgeThink boxed-answer prompt suffix, standardizing MCQ labels, mapping `reasoning_content` into Gemma-4 thought channel, appending boxed conclusion line only where absent, and filtering by independent verification and decontamination.
- **Replay Prompt Sources:** `NousResearch/hermes-function-calling-v1@dae3e1d2` (Apache-2.0), `allenai/tulu-3-sft-personas-instruction-following@fe0c7d35` (ODC-By 1.0), `HuggingFaceH4/ultrachat_200k@8049631c` (MIT), with `google/gemma-4-E4B-it@4ecc2ba6` BF16 teacher outputs subject to the **Gemma Terms of Use** (`https://ai.google.dev/gemma/terms`).
- **Framework:** Trained with Halo (`https://github.com/whitecircle/halo`).
