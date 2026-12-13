---
license: other
license_name: mixed-upstream-with-apache-2.0-and-gemma-tou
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

# EdgeThink — `H3-QAT-4` Training, Activation Calibration & Non-Sealed Evaluation Datasets

> **Competition Notice:** This dataset package was prepared **for the White Circle Halo Competition (`ft-gemma` track)** accompanying the permanently frozen standalone flagship **`H3-QAT-4`** (`johannn05/edgethink-gemma4-e4b-h3-qat-4@eaad65b60fe31dfd12a1c01374808e6a6cc85571`, `model.safetensors` SHA-256 `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`).
> **Rights & Viewer Format:** All permissively licensed prompts and all locally generated assistant traces are staged in **full text** inside typed, Hugging Face Dataset Viewer-compatible Parquet configs (`data/<config>/<split>.parquet`, with mirrored JSONL files for CLI tooling). Prompts from third-party competition-problem compilations whose upstream item copyrights are not independently cleared (`DeepScaleR-Preview-Dataset` math prompts and `OpenR1-Math-220k` / `NuminaMath-1.5` math prompts) use deterministic SHA-256-verified reconstruction pointers, and scraped `NuminaMath-1.5` human solutions (`reference_solution`) are permanently quarantined and stripped. Protected sealed evaluation benchmarks (`MATH-500`, `AIME 2024–2026`, `Final-300` gold, `S1`/`S2`/`S4`/`S5a` gold) are **never** included.

---

## 1. Dataset Composition & Split Summary

| Config | Split | Total Rows | Full-Text Rows | Pointer-Prompt Rows (Full Trace Retained) | Role & Split Boundary |
|---|---|---:|---:|---:|---|
| `shortest_natural_sft` *(default)* | `train` | **`4,612`** | `3,193` (general replay) | `1,419` (math prompts; full student traces included) | Primary SFT/QAT training corpus (`600` cumulative steps: Stage-1 `conv_w4_23` 350 steps + Stage-2 Wave D `h3_qat_23` 250 steps; `5,467,005` supervised tokens, `66.82%` math / `33.18%` replay). |
| `shortest_natural_sft` *(default)* | `test` | **`137`** | `84` (non-math replay) | `53` (math prompts; full BF16 teacher traces included) | Strictly held-out validation/loss split (`0` gradient steps; `39` tool_calling, `35` instruction_following, `10` general_qa, `53` math). |
| `activation_calibration` | `calibration` | **`172`** | `132` (non-math) | `40` (math prompts; full BF16 teacher traces included) | Separate Wave C PTQ activation-weighted fixed-affine INT3 calibration set (`219,878` rendered / `194,949` supervised tokens; `seed=20261207`; `0` overlap with `137` held-out test rows or `710` dev prompts). |
| `eval_style_controlled_math_60` | `eval` | **`60`** | `60` (original Apache-2.0) | `0` | Original EdgeThink synthetic math evaluation & style-controlled predictive likelihood check (`B0` integration smoke). |
| `eval_cal72_dev` | `eval` | **`72`** | `72` (original Apache-2.0) | `0` | Original EdgeThink synthetic adaptive-controller development check (`Cal-72`). |
| `eval_dev_math` | `eval` | **`150`** | `0` | `150` (DeepScaleR pointer prompts) | Frozen-710 development math suite (disclosed adaptive development selection bias). |
| `eval_80_tasks` | `eval` | **`80`** | `40` (`Nemotron-Science-v1` CC BY 4.0) | `40` (`OpenR1-Math-220k` pointers) | Verified Solver deterministic tool-use evaluation (never in `H3-QAT-4` training). |
| `eval_validation_160_v2` | `eval` | **`160`** | `80` (`Nemotron-Science-v1` CC BY 4.0) | `80` (`OpenR1-Math-220k` pointers; `reference_solution` stripped) | Independent math + quantitative STEM validation (never in `H3-QAT-4` training). |

### Exact Breakdown of `shortest_natural_sft` (`train` = `4,612` rows, `test` = `137` rows) and `activation_calibration` (`172` rows)

- **Mathematical training (`1,419` rows):** Prompts drawn from the deduplicated `train_math` partition of `agentica-org/DeepScaleR-Preview-Dataset@b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29` (`deepscaler.json` SHA-256 `4e9e7b18248d982b4498a54a6bdb37b1bb653cf5f77bc309fa67a6c2533c8ba4`). Candidate rollouts were generated by **Pilot B1 step 600** (`pilot_b1_w4_attn_down_act/pinned/checkpoint-600`, mixed W4 attention/down + clipped W3 gate/up trained from `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`) inside unmodified Halo `vllm-0.32.0-1.3.0` (`n=8` rollouts per prompt, `temperature=1.0`, `top_p=0.95`, `top_k=64`, `max_tokens=8192`, native Gemma-4 `enable_thinking=True`). Starting from `2,000` sampled groups (`16,000` rollouts), applying the post-hoc non-truncated/template-clean prompt slice yielded **`1,865` candidate groups (`14,920` rollouts; `groups.jsonl` SHA-256 `6b8b6eaf33cfd377d4ca0f30fbf68c4548226a5b68016fa1e87ca0e17b861758`, `grades.jsonl` SHA-256 `e1e7bb9b1ae18578b1571c0ac8cba33920ff86099b7fe51d63bb28b9e09f3da5`)**. Filtering to usable rollouts (`correct_strict == True and valid_format == True and not truncated`) and selecting the **shortest usable response per prompt** (ties broken by lowest rollout index `k`) reduced **`1,865` candidate groups to `1,419` retained mathematical training examples** (`mean = 2,574.6` supervised tokens, `median = 2,293`, `83.37% <= 4,096` tokens).
- **General replay (`3,193` training rows):** Intended explicitly for **capability retention** (preserving instruction following, native Gemma-4 `<|tool_call>` syntax, general QA, and thinking-on/off switching while math QAT adapts decoder weights):
  - `1,432` tool-calling rows (`NousResearch/hermes-function-calling-v1@dae3e1d28cfbcf4b915c04ea1e072030529b4bda`, thinking-on)
  - `951` instruction-following rows (`allenai/tulu-3-sft-personas-instruction-following@fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e`, mixed thinking-on/off)
  - `810` general QA rows (`HuggingFaceH4/ultrachat_200k@8049631c405ae6576f93f445c6b8166f76f5505a`, mixed thinking-on/off)
  - All `3,193` replay assistant traces, all `137` held-out test assistant traces, and all `172` calibration assistant traces were generated locally by stock **`google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`** inside unmodified Halo `vllm-0.32.0-1.3.0`.
- **Activation calibration (`172` rows):** Deterministically drawn (`seed=20261207`, target `220,000` rendered tokens, actual `219,878` tokens / `194,949` supervised tokens; `calibration_rows.jsonl` SHA-256 `0cf864e3ea1a575f5784797b82f683a6016c281ebdb83104b95d572d255c28c5`) across `40` math (`55.02%` tokens), `37` general QA (`22.01%`), `51` instruction following (`13.00%`), and `44` tool calling (`9.97%`), used solely for Wave C activation-weighted fixed-affine INT3 grid calibration (`0` gradient steps).
- **Explicit Exclusions:** `0` Baseten Model API outputs appear in any training target; `795` post-decontam (`981` raw) scraped `NuminaMath-1.5` human solutions are permanently quarantined and excluded; `0` MMLU-Pro, `MATH-500`, `AIME 2024–2026`, or `Final-300` rows appear in training or calibration.

---

## 2. Source-by-Source Licensing & Provenance Audit

All upstream licenses and immutable 40-character commit SHAs were verified via anonymous Hugging Face Hub API queries on `2026-12-12`. **Clear distinction:** Original upstream datasets supply prompts only (except original EdgeThink Apache-2.0 synthetic eval suites); all assistant training/calibration completions are newly derived/generated artifacts produced locally in Halo 1.3.0.

| Source Repository | Immutable Revision (40-char SHA) | Upstream Config / Split | Verified Upstream License | Prompt Redistribution Rights | Generated Trace Rights | Attribution Obligations | Row Count (by split) | Staged Mode | Restriction / Decision Rationale |
|---|---|---|---|---|---|---|---:|---|---|
| `NousResearch/hermes-function-calling-v1` | `dae3e1d28cfbcf4b915c04ea1e072030529b4bda` | default / train | **Apache-2.0** | Permissive (redistribution allowed) | Locally generated by `google/gemma-4-E4B-it@4ecc2ba6` (Hub `apache-2.0`; Gemma ToU acknowledged) | Apache-2.0 notice + modification statement | `1,432` train, `39` test, `44` cal | **Full-text** (prompts + traces) | Fully permissive upstream & generator. |
| `allenai/tulu-3-sft-personas-instruction-following` | `fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e` | default / train | **ODC-By 1.0** | Permissive with attribution | Locally generated by `google/gemma-4-E4B-it@4ecc2ba6` (`apache-2.0`) | ODC-By 1.0 attribution notice | `951` train, `35` test, `51` cal | **Full-text** (prompts + traces) | Fully permissive with ODC-By attribution. |
| `HuggingFaceH4/ultrachat_200k` | `8049631c405ae6576f93f445c6b8166f76f5505a` | default / `train_sft` | **MIT** | Permissive with notice | Locally generated by `google/gemma-4-E4B-it@4ecc2ba6` (`apache-2.0`) | MIT copyright & permission notice | `810` train, `10` test, `37` cal | **Full-text** (prompts + traces) | Fully permissive upstream & generator. |
| `agentica-org/DeepScaleR-Preview-Dataset` | `b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29` (`deepscaler.json` SHA `4e9e7b18...`) | `deepscaler.json` | **MIT** (repo card; README notes mixed AIME/AMC/Omni-MATH competition problems) | **Ambiguous third-party problem statements** (underlying competition copyrights not independently cleared) | Locally generated `Pilot B1 step 600` (`1,419` train) & stock `google/gemma-4-E4B-it@4ecc2ba6` (`53` test, `40` cal) — full traces staged | MIT notice + competition-problem provenance disclosure | `1,419` train, `53` test, `40` cal, `150` `dev_math` | **Pointer prompts + Full-text traces** | Conservative legal precaution: prompts use deterministic SHA-256 reconstruction pointers (`prompt_sha256` verified 100%) pending owner choice vs full MIT-card text. |
| `nvidia/Nemotron-Science-v1` *(eval only — NOT in H3 training)* | `8c656d058a5646c5a9af8c1902e645d0fc087eef` | `data/RQA.jsonl`, `data/MCQ.jsonl` | **CC BY 4.0** | Permissive with attribution & change indication | Eval items only (never in `H3-QAT-4` training) | *"Nemotron-Science-v1, NVIDIA, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Modifications: subset filtering, answer normalization, and prompt formatting."* | `40` (`eval_80`), `80` (`val_160_v2`) | **Full-text** | Fully permissive with CC BY 4.0 attribution. |
| `open-r1/OpenR1-Math-220k` *(eval only — NOT in H3 training)* | `e4e141ec9dea9f8326f4d347be56105859b2bd68` | `default` / `train` | **Apache-2.0** (compilation over `AI-MO/NuminaMath-1.5`) | **Restricted / uncleared third-party scraped olympiad statements**; `reference_solution` permanently quarantined & stripped | Eval items only (never in `H3-QAT-4` training) | Apache-2.0 notice + NuminaMath-1.5 provenance caveat | `40` (`eval_80`), `80` (`val_160_v2`) | **Pointer prompts only** (`reference_solution` stripped) | Scraped third-party human solutions (`© John Scholes`, etc.) unconditionally stripped; prompts pointer-only. |
| EdgeThink Original Synthetic Suites (`style_controlled_math_60`, `cal72_dev`) | Repo commit on submission branch | N/A (original EdgeThink code) | **Apache-2.0** | Original author-created synthetic evaluation suites | Original | EdgeThink Apache-2.0 | `60` (`style_60`), `72` (`cal72_dev`) | **Full-text** | 100% original competition artifacts. |
| Sealed / Public Benchmark Suites (`MATH-500`, `AIME 2024–2026`) | `MATH-500@6e4ed1a2`, `aime_2024@2fe88a2f`, `aime_2025@c94da77e`, `aime_2026@d61f4868` | Upstream HF repos | `MathArena`: **CC-BY-NC-SA-4.0**; `MATH-500`/`aime_2024`: **undeclared** | **NOT redistributed** | Eval only; fetched anonymously at runtime via `token=False` | Upstream citations in `reproduce_eval.py` | `0` rows in this repo | **Excluded (fetched directly at eval)** | Never redistributed; zero contamination with training/calibration. |

---

## 3. Matched Post-Training Attribution Evidence

On the five-arm sealed `MATH-500` + `AIME 2024–2026` evaluation (`5` arms × `590` prompts × `3` decoding seeds = `8,850` completions, `1` training seed; `logs/sealed_5arm_summary_sanitized.json`), holding deployment quantization fixed at nominal W4 decoder (`MarlinLinearKernel`) + INT4 PLE (`Trained W4-4` vs post-hoc `Untrained Stock W4-4`, both `6,095,091,300` B) isolates the effect of the Stage-1 `shortest_natural_sft` post-training recipe at fixed nominal precision (separate post-hoc Holm families `m=12`, distinct from the original primary 4-arm `m=9` family):

- **Overall-590:** `Untrained Stock W4-4` `52.15%` strict / `67.74%` relaxed → `Trained W4-4` `71.13%` strict / `73.45%` relaxed:
  - *Three-seed paired (`m=12`, `B=10,000`):* **`+18.98 pp [+16.44, +21.64]`** strict, **`+5.71 pp [+3.79, +7.68]`** relaxed (`p_holm_plus_one = 0.0024` for both).
  - *Seed-0 matched paired (`m=12`, `B=10,000`):* **`+19.322 pp [+15.593, +23.220]`** strict, **`+6.780 pp [+3.729, +10.000]`** relaxed (`p_holm_plus_one = 0.0024` for both).
- **MATH-500:** `Untrained Stock W4-4` `57.27%` strict / `74.73%` relaxed → `Trained W4-4` `79.00%` strict / `81.40%` relaxed:
  - *Three-seed paired (`m=12`, `B=10,000`):* **`+21.73 pp [+18.87, +24.67]`** strict, **`+6.67 pp [+4.60, +8.73]`** relaxed (`p_holm_plus_one = 0.0024` for both).
  - *Seed-0 matched paired (`m=12`, `B=10,000`):* **`+20.80 pp [+16.60, +25.00]`** strict, **`+7.20 pp [+3.80, +10.60]`** relaxed (`p_holm_plus_one = 0.0024` for both).
- **Guardrails:** Strict-minus-relaxed differences are descriptive scoring accounting only (not causal decomposition of reasoning vs. formatting); AIME 2024–2026 relaxed accuracy drops at untrained compression (`38.89%` BF16 → `28.89%` Untrained W4-4) and is not substantially recovered by post-training (`29.26%` Trained W4-4, `27.04%` H3-QAT-4); individual training recipe components are not isolated, and `H3-QAT-4` end-to-end vs `Stock BF16` remains multifactorial.

---

## 4. Contamination Safeguards & Audits

1. **Public `MATH-500` Five-Level Audit (`docs/release_drafts/MATH500_CONTAMINATION_AUDIT.md`):** Independently audited all `4,612` training rows, `172` activation calibration rows, and `137` held-out test rows (both raw source prompts and wrapped training representations) against public `HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` (`test.jsonl` SHA-256 `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132`, prompts only) across exact, normalized, fuzzy 13-gram, word-shingle near-duplicate, and structural/template matching.
2. **Historical Owner-Only Sealed Adjudication (`logs/historical_audit/owner_adjudication_sanitized.json`, SHA-256 `2d2ae878...`):** Across 25 owner-run 5-level scans (`MATH-500`, `AIME 2024–2026`, `dev_math`), `0` exact/normalized/13-gram/structural hits occurred; `3` automated `near_duplicate` flags (`2` unique pairs) were owner-adjudicated as `template_similarity` (`0` genuine duplicates). Critically, the single historical `MATH-500` near-duplicate flag (`train_math/35022/s0`) originated in the **`137`-row held-out validation/test split**, **NOT** in the `172`-row activation calibration set (which passed all checks) and had **zero gradient-training exposure**; a separate `dev_math` template-similarity flag had traced exposure through the earlier W4 training stage.
3. **Non-Overclaiming Boundary:** Automated contamination checks apply strictly to the audited sources and matching thresholds and do not prove universal absence of upstream pretraining overlap.

---

## 5. Deterministic Reconstruction & Generation Commands

Reconstruct all DeepScaleR pointer-prompt rows (`4,612` train, `137` test, `172` calibration, `150` `dev_math`) anonymously (`token=False`) with `100%` per-row SHA-256 verification against `agentica-org/DeepScaleR-Preview-Dataset@b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29` (`deepscaler.json` SHA-256 `4e9e7b18...`):

```bash
# Reconstruct pointer splits anonymously with exact per-row SHA-256 checks
python3 scripts/edgethink/build_dataset_release_bundle.py \
  --reconstruct-from-hf \
  --out-dir /tmp/edgethink_reconstructed_sft

# Deterministically regenerate shortest_natural_sft from pinned rollouts + mix manifests
python3 scripts/edgethink/sft_efficiency_data.py mixes --out /tmp/edgethink_sft_20a

# Deterministically regenerate the 172-row activation calibration split (seed=20261207)
python3 scripts/edgethink/calibration_rows.py --out-dir /tmp/edgethink_cal_172
```
