---
license: gemma
base_model: google/gemma-4-E4B-it
base_model_relation: quantized
tags:
  - white-circle-halo-competition
  - gemma4
  - quantization
  - qat
  - compressed-tensors
  - vllm
  - edgethink
---

# EdgeThink — Frozen Standalone Flagship `H3-QAT-4` (Native Hybrid INT3/INT4 Gemma 4 E4B)

> **Competition Notice:** This model checkpoint was trained and packaged **for the White Circle Halo Competition (`ft-gemma` track)** using unmodified Halo 1.3.0 (`DistributedSFTTrainer` + `AdamWBF16`, pinned `base_commit e4048dd7cbbfbc71dacf58281fa0f9063675af9f`) and serves natively on unmodified Halo `vllm-0.32.0-1.3.0`.
> **Freeze Status:** **FORMALLY FROZEN** as the standalone competition flagship on **2026-12-09**. Local release draft — do not flip public until owner authorizes publication and embeds Thursday sealed evaluation metrics.

## Model Summary

`H3-QAT-4` compresses [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (pinned revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, `15.99 GB` BF16) to **`5.91 GB` (`5,914,469,108` bytes) serialized** / **`5.97 GiB` loaded GPU memory** (`-9.39 GiB` vs BF16, `-5.11 GiB` vs Google Official W4 QAT `11.08 GiB`), running strictly through native unmodified `compressed-tensors` kernels in Halo's vLLM 0.32.0 image:

- **Decoder MLP gate/up projections (`84` layers, `56.6%` of decoder linear weights):** Fixed asymmetric affine **INT3 (`g=32`)**, dispatched natively via `HummingLinearKernel`.
- **Decoder attention & down projections (`174` layers):** Live symmetric **INT4 (`g=64`)**, dispatched natively via `MarlinLinearKernel`.
- **Effective physical decoder bit-width:** `3.879` bits/weight.
- **Per-Layer Embeddings (PLE):** Trained frozen in BF16; deployed natively packed to **INT4 (`g=128`)** (`CompressedTensorsEmbeddingWNA16Int`), saving `3.897 GiB` serialized vs BF16 PLE.
- **Non-decoder components (`1,818` tensors including `embed_tokens` / tied `lm_head`):** Bit-identical to stock `google/gemma-4-E4B-it`.
- **Cross-GPU Verification:** Verified natively on both **NVIDIA RTX PRO 6000 (`sm_120`)** and **NVIDIA B200 (`sm_100`)** (`8/8` greedy match, `99.01%` top-1 logit agreement; `logs/23e/b200_compare_h3qat4_smoke1.json`).

## Verified Frozen Artifact Identity

| Artifact Field | Exact Verified Value |
|---|---|
| Checkpoint Name | `H3-QAT-4` (`h3_qat_ple_int4`) |
| Private Staging Repo | `johannn05/edgethink-h3-qat-4-fallback` |
| `model.safetensors` Size | `5,914,469,108` bytes (`5.508 GiB` / `5.914 GB`) |
| `model.safetensors` SHA-256 | `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3` |
| Served Decoder Linear Parity SHA-256 | `441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe` |
| Continuous Decoder Master SHA-256 | `c109dac12f1c4f587287b9bad03594c80b38696b317ac5ca134e9e79e139bc34` (`7,780,467,752` B) |
| Calibrated Fixed-Affine Grid SHA-256 | `3049efa31c09ab22df4f730dbdecd90fe020cbcb9cd14d419d2aab4e4f7784bc` |
| Training Lineage | `Stock BF16` → Stage 1 W4 SFT `conv_w4_23` (`350` steps, master `acb4226f...`) → Wave C PTQ Fixed-Affine Calibration `H3-Affine-4` (`172` cal rows, grid `3049efa3...`) → Stage 2 Wave D `H3-QAT-4` (`250` steps on `shortest_natural_sft`, master `c109dac1...`, packed `83f8829e...`; `600` cumulative gradient steps) |

*(Experimental post-Wave-D controls `G1 v4` [`3c62e958...`, NOT_QUALIFIED] and `G0 v5` [`85c3304d...`, failed Gate C] are archived separately as negative/exploratory controls and are NOT part of the frozen flagship weights.)*

## Evaluation Summary (Standalone Single-Shot Checkpoint Only)

> **Metric Separation & Selection-Bias Disclosure:** Every metric below is **standalone single-shot inference using only this checkpoint's weights** (zero test-time cloud LLM calls; any post-freeze adaptive/deterministic-verifier system is reported separately). Because development decisions were iteratively screened on Frozen 710, **Frozen 710 reflects adaptive selection bias**. Thursday's owner-operated sealed evaluation (`MATH-500` + `AIME 2024–2026`) eliminates dev-split selection bias, **but sealed public math benchmarks still do not prove zero overfitting or zero upstream pretraining exposure**.

- **Frozen 710 Development Suites (3 inference seeds `0, 1, 2`, RTX PRO 6000, `temp=1.0, top_p=0.95, top_k=64`):**
  - `dev_math` (`150`): `56.44%` strict / `56.67%` relaxed (`+2.22 pp [-1.78, +6.22]` strict / `+2.00 pp` relaxed vs PTQ `H3-Affine-4` [`p_holm = 1.0`]; `+16.89 pp` strict [`p_holm = 0.0024`] vs `Google Official W4 QAT` [`39.56%` strict / `58.89%` relaxed] and vs `Stock W4 PTQ` [`39.56%` strict / `53.56%` relaxed])
  - `MMLU-Pro` non-math (`240`): `64.58%` (`+4.03 pp` vs `H3-Affine-4` [`60.56%`])
  - `IFEval` (`160`): `83.13%`
  - `BFCL` tool-use (`160`): `88.75%`
- **Independent `validation_160_v2` (2 inference seeds `0, 1`, `80` math + `80` STEM):** `148/320` (`46.25%`: Seed 0 `73/160`, Seed 1 `75/160`).
- **Serving & Memory (unmodified `vllm-0.32.0-1.3.0`, RTX PRO 6000):**
  - Plain throughput: `213.2 tok/s` (`c=1`), `2,798.1 tok/s` (`c=32`, `1.74x–1.82x` Stock BF16).
  - Strict `12 GiB` allocator-proxy ceiling: **`11,887 MiB` overall peak** (`< 12,288 MiB`, `187,848` KV tokens, `32/32` complete), whereas `Google Official W4 QAT` (`11.08 GiB` weights) OOMs at startup under the matched 12 GiB and 8 GiB caps. *(Allocator-capped 96 GB RTX PRO 6000 proxy—NOT verified physical 8/12 GB consumer GPU hardware; `8 GiB` proxy steady-state `8,165 MiB` with `8,747 MiB` init transient.)*
- **Sealed Evaluation (`MATH-500` `500` + `AIME 2024–2026` `90`, 3 seeds):** *[To be inserted after Thursday morning owner-only sealed run.]*

## Credential-Free Reproduction

Inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` with `HF_TOKEN` unset and empty `HF_HOME`:
```bash
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME=/tmp/edgethink_empty_hf \
  python3 -u scripts/edgethink/reproduce_eval.py \
  --base-model google/gemma-4-E4B-it --base-revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c \
  --trained-model johannn05/<PUBLIC_H3_QAT_4_REPO> --trained-revision <PUBLIC_MODEL_REV> \
  --eval-dataset johannn05/<PUBLIC_EVAL_DATASET_REPO> --eval-dataset-file eval/dev_math.jsonl \
  --eval-dataset-revision <PUBLIC_DATASET_REV> \
  --max-num-batched-tokens 16384 --anonymous \
  --out-dir /tmp/edgethink_eval_out --seed 0 --report_to=none
```

## Licensing, Attribution & Limitations

- **License:** Derived from `google/gemma-4-E4B-it` (`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`; observed on HF Hub as non-gated `apache-2.0`—verify live Hub license metadata before final publish and honor Gemma Terms of Use where applicable). Companion training/evaluation code is licensed under Apache 2.0 (preserving Halo's license and White Circle Supplemental Terms).
- **Training Data Provenance:** Trained via inherited lineage (`conv_w4_23` 350 steps → Wave C PTQ → Wave D `H3-QAT-4` 250 steps) on `shortest_natural_sft`: `3,193` non-math train + `137` held-out test assistant targets from stock `google/gemma-4-E4B-it@4ecc2ba6` and `1,419` math train completions from `Pilot B1 step 600` (`groups.jsonl` SHA-256 `6b8b6eaf...`), over `DeepScaleR` [MIT card], `Tulu-3` [ODC-By], `Hermes` [Apache-2.0], and `UltraChat` [MIT] prompts (`0` Baseten API text in training targets; `795` NuminaMath human solutions quarantined and excluded). See the companion dataset card for full attribution notices and redistribution-vs-pointer resolution.
- **Untested Future Work:** Fresh on-policy `H3-QAT-4` hybrid SMPO (Prompt 21D SMPO ran on earlier Arm B-350, not `H3-QAT-4`) and Halo 1.3.0 offline privileged-context self-distillation remain untested future directions outside this frozen checkpoint.
- **Contamination & Statistical Caveats:**
  - Five-level automated owner decontamination scans (`exact`, `normalized`, `fuzzy_13gram`, `near_duplicate`, `structural`) across `MATH-500` (`500`), `AIME 2024–2026` (`90`), and `dev_math` (`150`) plus owner adjudication of `3` automated `near_duplicate` flags (`template_similarity`, `same_answer_or_isomorphic: "no"`) found `0` genuine duplicates, **but automated checks and pair adjudication cannot prove universal absence of pretraining overlap or deep semantic paraphrases**.
  - Inference-seed replication (`seeds 0, 1, 2`) bounds decoding variance only and does not constitute independent training-seed replication.
  - Constrained-memory benchmarks are RTX PRO 6000 allocator-proxy measurements, not physical consumer GPU validation.
