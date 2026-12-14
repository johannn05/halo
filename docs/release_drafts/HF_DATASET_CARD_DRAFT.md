---
license: other
license_name: mixed-upstream-with-apache-2.0
license_link: https://huggingface.co/datasets/johannn05/edgethink-gemma4-e4b-datasets/blob/main/README.md
tags:
  - white-circle-halo-competition
  - gemma4
  - sft
  - qat
  - math
  - instruction-following
  - tool-use
  - edgethink
configs:
  - config_name: shortest_natural_sft
    default: true
    data_files:
      - split: train
        path: data/shortest_natural_sft/train.parquet
      - split: test
        path: data/shortest_natural_sft/test.parquet
  - config_name: activation_calibration
    data_files:
      - split: calibration
        path: data/activation_calibration/calibration.parquet
  - config_name: eval_style_controlled_math_60
    data_files:
      - split: eval
        path: data/eval_style_controlled_math_60/eval.parquet
  - config_name: eval_cal72_dev
    data_files:
      - split: eval
        path: data/eval_cal72_dev/eval.parquet
  - config_name: eval_dev_math
    data_files:
      - split: eval
        path: data/eval_dev_math/eval.parquet
  - config_name: eval_80_tasks
    data_files:
      - split: eval
        path: data/eval_80_tasks/eval.parquet
  - config_name: eval_validation_160_v2
    data_files:
      - split: eval
        path: data/eval_validation_160_v2/eval.parquet
---

# EdgeThink `H3-QAT-4` Training, Calibration & Evaluation Datasets

Prepared for the **White Circle Halo Competition (`ft-gemma` track)** accompanying [`johannn05/edgethink-gemma4-e4b-h3-qat-4`](https://huggingface.co/johannn05/edgethink-gemma4-e4b-h3-qat-4) (`eaad65b60fe31dfd12a1c01374808e6a6cc85571`), trained with [Halo](https://github.com/whitecircle/halo).

[Research writeup](https://huggingface.co/spaces/johannn05/where-the-bits-go) · [Code repository](https://github.com/johannn05/halo/tree/final-submission) · [Pinned data revision `b2af0a98`](https://huggingface.co/datasets/johannn05/edgethink-gemma4-e4b-datasets/tree/b2af0a98947e03bc8df7c3d016f6dd23163c15e7)

*Note: All data files and `SHA256SUMS` are pinned at revision `b2af0a98947e03bc8df7c3d016f6dd23163c15e7` (sanitized trajectory archive pinned at `a978af888b577ac6f06265be415d8c2195213f36`). Any newer revision on this repository is metadata-only (`README.md`) and does not alter data files or checksums.*

## Dataset Composition

| Config | Split | Rows | Full-Text Rows | Pointer-Prompt Rows (Full Traces Included) | Role |
|---|---|---:|---:|---:|---|
| `shortest_natural_sft` *(default)* | `train` | **`4,612`** | `3,193` | `1,419` | Primary training set (`1,419` math + `1,432` Hermes + `951` Tulu-3 + `810` UltraChat) |
| `shortest_natural_sft` *(default)* | `test` | **`137`** | `84` | `53` | Held-out validation split (`0` gradient steps) |
| `activation_calibration` | `calibration` | **`172`** | `132` | `40` | Stage-2 activation-weighted INT3 calibration (`219,878` rendered / `194,949` supervised tokens; `seed=20261207`) |
| `eval_style_controlled_math_60` | `eval` | `60` | `60` | `0` | Original EdgeThink synthetic math integration smoke |
| `eval_cal72_dev` | `eval` | `72` | `72` | `0` | Original EdgeThink synthetic controller dev set |
| `eval_dev_math` | `eval` | `150` | `0` | `150` | DeepScaleR development math split |
| `eval_80_tasks` | `eval` | `80` | `40` | `40` | Deterministic tool-use evaluation (not trained on) |
| `eval_validation_160_v2` | `eval` | `160` | `80` | `80` | Math + STEM validation (not trained on; `reference_solution` stripped) |

Protected evaluation suites (`MATH-500`, `AIME 2024–2026`, `MMLU-Pro`, `IFEval`, `BFCL`) are never included here and are fetched directly from their pinned public Hub repositories at evaluation time.

## Generation Provenance & Redistribution Boundaries

- **Mathematical training traces (`1,419` rows):** Prompts come from `agentica-org/DeepScaleR-Preview-Dataset@b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29` (`deepscaler.json` SHA-256 `4e9e7b18248d982b4498a54a6bdb37b1bb653cf5f77bc309fa67a6c2533c8ba4`). Assistant traces were generated locally in Halo `vllm-0.32.0-1.3.0` by **Pilot B1 step 600** (an earlier internal exploratory QAD checkpoint — not the final `H3-QAT-4` model) by sampling `8` rollouts per prompt across `1,865` candidate groups and selecting the shortest valid, non-truncated, strict-correct response. **Limitation:** Pilot B1 step 600 is unpublished, so regenerating the 1,419 historical rollouts from scratch is not independently possible; however, all 1,419 assistant traces are released verbatim here to support direct 4-stage retraining of `H3-QAT-4`.
- **General replay, held-out test, and calibration traces (`3,193` train + `137` test + `172` calibration):** All assistant traces were generated locally by stock **`google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`** in unmodified Halo `vllm-0.32.0-1.3.0`. Zero Baseten API outputs and zero human-authored competition solutions appear in training targets.
- **Source-aware pointer policy:** Prompts from permissively licensed datasets (`Hermes` Apache-2.0, `Tulu-3` ODC-By 1.0, `UltraChat` MIT, `Nemotron-Science-v1` CC BY 4.0) and all locally generated assistant traces are published in full text. Prompts from `DeepScaleR-Preview-Dataset` and `OpenR1-Math-220k` (which aggregate third-party competition problems without cleared item-level redistribution rights) are published as deterministic SHA-256-verified pointers, and scraped `NuminaMath-1.5` human solutions (`reference_solution`) are stripped.

## Source Revisions & Licenses

| Source Repository | Pinned Revision | License | Staged Mode |
|---|---|---|---|
| `NousResearch/hermes-function-calling-v1` | `dae3e1d28cfbcf4b915c04ea1e072030529b4bda` | Apache-2.0 | Full-text prompts + traces (`1,432` train / `39` test / `44` cal) |
| `allenai/tulu-3-sft-personas-instruction-following` | `fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e` | ODC-By 1.0 | Full-text prompts + traces (`951` train / `35` test / `51` cal) |
| `HuggingFaceH4/ultrachat_200k` | `8049631c405ae6576f93f445c6b8166f76f5505a` | MIT | Full-text prompts + traces (`810` train / `10` test / `37` cal) |
| `agentica-org/DeepScaleR-Preview-Dataset` | `b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29` | MIT card (mixed third-party math statements) | SHA-256 pointer prompts + full-text traces (`1,419` train / `53` test / `40` cal / `150` `dev_math`) |
| `nvidia/Nemotron-Science-v1` *(eval only)* | `8c656d058a5646c5a9af8c1902e645d0fc087eef` | CC BY 4.0 | Full-text (`40` `eval_80` / `80` `val_160_v2`; modified: subset filtering & formatting) |
| `open-r1/OpenR1-Math-220k` *(eval only)* | `e4e141ec9dea9f8326f4d347be56105859b2bd68` | Apache-2.0 compilation | Pointer prompts only; `reference_solution` stripped (`40` `eval_80` / `80` `val_160_v2`) |
| EdgeThink synthetic suites (`style_60`, `cal72_dev`) | Repo commit | Apache-2.0 | Full-text (`60` / `72`) |

Original upstream datasets retain their respective licenses and are not relicensed under Apache-2.0; see [`NOTICE`](https://github.com/johannn05/halo/blob/final-submission/NOTICE).

## Deterministic Reconstruction & Calibration Tokenization

Run from a clean checkout of [`johannn05/halo@final-submission`](https://github.com/johannn05/halo/tree/final-submission) (anonymous, zero tokens required):

```bash
python3 scripts/edgethink/build_dataset_release_bundle.py \
  --reconstruct-from-hf \
  --dataset-repo johannn05/edgethink-gemma4-e4b-datasets \
  --dataset-revision b2af0a98947e03bc8df7c3d016f6dd23163c15e7 \
  --save-arrow \
  --tokenize-calibration \
  --out-dir /tmp/edgethink_sft_rebuilt
```

This deterministically reconstructs and cryptographically verifies:
- `shortest_natural_sft/train.jsonl` (`4,612` rows, SHA-256 `ec219d52d2248f1b7e1a3af54c24abea023af82802a8c3afee94fb6fa0884036`) & `test.jsonl` (`137` rows, SHA-256 `a2e5d70abc4679a9a0f0898316421c77c2e859d982a6c73c41cfc646d4b95bbb`) with **0 field diffs** against the Arrow `DatasetDict` (`shortest_natural_sft_dataset/`) consumed by Stages 1 & 3.
- Tokenized `calibration/calibration_rows.jsonl` (`172` rows, `219,878` tokens, exact byte-for-byte SHA-256 `0cf864e3ea1a575f5784797b82f683a6016c281ebdb83104b95d572d255c28c5`) using pinned `google/gemma-4-E4B-it@4ecc2ba6` and `configs/edgethink/gemma4_edgethink_train.jinja`.

## Contamination Audit & Accompanying Trajectories

- **Public `MATH-500` 5-level audit:** `0/4,612` training hits, `0/172` calibration hits, `1/137` held-out test template-similarity flag (`0` genuine duplicates; does not rule out base-model pretraining overlap). See [`MATH500_CONTAMINATION_AUDIT.md`](https://github.com/johannn05/halo/blob/final-submission/docs/release_drafts/MATH500_CONTAMINATION_AUDIT.md).
- **Competition trajectory archive:** Strictly workspace-isolated sanitized archive (`86` sessions, `55,684,255` B, SHA-256 `dad5ddfc11dabdb745effff025e1a6ec1ab0deb8222fa368cf96be70ca909cd9`) is hosted at revision `a978af888b577ac6f06265be415d8c2195213f36`: `trajectories/edgethink_trajectories_sanitized_v2.tar.gz`.

Team lead: `@johannn05`
