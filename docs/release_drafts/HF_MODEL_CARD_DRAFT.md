---
license: apache-2.0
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

# EdgeThink `H3-QAT-4` (Mixed INT3/INT4 Gemma 4 E4B)

Developed for the **White Circle Halo Competition (`ft-gemma` track)** using unmodified **Halo 1.3.0** (`scripts/training/sft.py`, `DistributedSFTTrainer`, `AdamWBF16`; pinned `base_commit e4048dd7cbbfbc71dacf58281fa0f9063675af9f`).

[Research writeup](https://huggingface.co/spaces/johannn05/where-the-bits-go) · [Code repository](https://github.com/johannn05/halo/tree/final-submission) · [Training dataset](https://huggingface.co/datasets/johannn05/edgethink-gemma4-e4b-datasets/tree/b2af0a98947e03bc8df7c3d016f6dd23163c15e7)

## Model Overview

`H3-QAT-4` compresses [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) (`15.993 GB` serialized BF16) to **`5.914 GB`** (`5,914,469,108` B) using mixed INT3/INT4 decoder quantization, activation-weighted calibration, quantization-aware recovery training, and INT4 per-layer embeddings (PLE). It serves natively on unmodified vLLM 0.32.0 (`compressed-tensors 0.17.0`) with zero custom CUDA kernels and zero CPU offloading on a 12 GB RTX 5070.

| Field | Value |
|---|---|
| Evaluated weight revision (frozen) | `eaad65b60fe31dfd12a1c01374808e6a6cc85571` |
| `model.safetensors` size / SHA-256 | `5,914,469,108` B · `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3` |
| Base model & revision | `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` |
| Decoder quantization | 84 `gate_proj`/`up_proj` at fixed affine INT3 (`g=32`, `HummingLinearKernel`); 174 attention + `down_proj` at symmetric INT4 (`g=64`, `MarlinLinearKernel`) |
| Per-layer embeddings (PLE) | Per-channel INT4 (`g=128`, `CompressedTensorsEmbeddingWNA16Int`, `1.35 GiB` vs BF16 `5.25 GiB`) |
| Memory footprint | `5.91 GB` serialized · `4.52 GiB` text GPU params · `4.73 GiB` text-only loaded (RTX 5070) · `5.97 GiB` multimodal loaded (RTX PRO 6000) |
| Verified serving runtime | `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (RTX 5070 12 GB, RTX PRO 6000, B200) |

*Note: Evaluated weights are permanently frozen at revision `eaad65b60fe31dfd12a1c01374808e6a6cc85571`. Any newer commit on this repository is metadata-only (`README.md`).*

## Quickstart (vLLM on 12 GB RTX 5070)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
vllm serve johannn05/edgethink-gemma4-e4b-h3-qat-4 \
  --revision eaad65b60fe31dfd12a1c01374808e6a6cc85571 \
  --dtype bfloat16 --max-model-len 2048 --max-num-batched-tokens 1024 \
  --max-num-seqs 4 --kv-cache-memory-bytes 2684354560 \
  --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' --cpu-offload-gb 0
```

On a physical RTX 5070 12 GB (`vllm-0.32.0-1.3.0`, compiled CUDA graphs, zero CPU offload), `H3-QAT-4` serves 2K/4K/8K contexts (`131.6 tok/s` at `c=1`, `436.5 tok/s` at `c=4` with 8K context and `3.0 GiB` KV cache), whereas Google W4 QAT OOMs on matched 2K and Stock BF16 OOMs on both. (This is strictly a native Halo/vLLM comparison; GGUF/llama.cpp/mobile runtimes are outside scope.)

## Evaluation Summary

Math results cover `MATH-500` (500) + `AIME 2024–2026` (90) across 3 decoding seeds (`0, 1, 2`; `temp=1.0`, `top_p=0.95`, `top_k=64`, `max_tokens=6144`, `enable_thinking=True`) on `1x RTX PRO 6000`:

| Benchmark | Stock BF16 | Google W4 QAT | `H3-QAT-4` |
|---|---:|---:|---:|
| Checkpoint size | `15.99 GB` | `11.51 GB` | **`5.91 GB`** |
| Text GPU parameter inventory | `13.90 GiB` | `9.83 GiB` | **`4.52 GiB`** |
| Overall-590 — strict (submitted objective) | `61.13%` | `46.67%` | **`70.45%`** (`+9.32 pp`) |
| Overall-590 — frozen relaxed | `68.31%` | `69.83%` | **`72.15%`** (`+3.84 pp`) |
| Overall-590 — format-tolerant sensitivity | **`76.44%`** | `71.86%` | `72.43%` (`-4.01 pp`) |
| MATH-500 — format-tolerant sensitivity | **`83.07%`** | `78.47%` | `80.60%` |
| AIME 2024–2026 — format-tolerant sensitivity | **`39.63%`** | `35.19%` | `27.04%` |
| MMLU-Pro-700 (`K=1`) | **`68.29%`** | `65.43%` | `61.71%` (`-6.58 pp`) |
| IFEval (`327`) | `78.90%` | **`79.82%`** | `79.51%` |
| BFCL v3 single-turn (`300`, first attempt) | `84.00%` | `85.67%` | **`90.00%`** |

- At matched 4-bit precision (`Trained W4-4` vs `Untrained Stock W4-4`), post-training recovers **`+3.07 pp`** on MATH-500 (`78.80% → 81.87%`) under format-tolerant grading (`+21.73 pp` strict).
- **3-seed anonymous evaluation command:** See [`README.md`](https://github.com/johannn05/halo/blob/final-submission/README.md) and [`scripts/edgethink/reproduce_eval.py`](https://github.com/johannn05/halo/blob/final-submission/scripts/edgethink/reproduce_eval.py) (`--suite math590_public --seeds 0,1,2`).

## Training Recipe

Produced in four stages from `google/gemma-4-E4B-it@4ecc2ba6` on `4,612` training examples and `172` calibration examples (`seed=42`, `lr=2.5e-6`, effective batch size `8`, cosine schedule, `18` warmup steps, `max_length=9216`):

1. **Stage 1 (`halo:hopper-1.3.0`, 1× H200):** 350 steps symmetric W4 (`g=64`) QAT across all 258 decoder linears.
2. **Stage 2 (`halo:vllm-0.32.0-1.3.0`, 1× RTX PRO 6000):** Activation-weighted affine INT3 (`g=32`) calibration of 84 `gate`/`up` matrices on the 172 calibration rows.
3. **Stage 3 (`halo:hopper-1.3.0`, 1× H200):** 250 steps hybrid QAT recovery with frozen INT3 scales/zero points and live symmetric W4 attention/`down` linears.
4. **Stage 4 (`halo:vllm-0.32.0-1.3.0`, 1× RTX PRO 6000):** Dense INT3 bitstream packing, Marlin INT4 packing, and per-channel INT4 (`g=128`) PLE export.

Full orchestrator (supports HF Jobs `HF_BUCKET` mode and zero-bucket `MODE=local`): [`scripts/edgethink/retrain_h3.sh`](https://github.com/johannn05/halo/blob/final-submission/scripts/edgethink/retrain_h3.sh) and [`docs/REPRODUCIBILITY_CHECKLIST.md`](https://github.com/johannn05/halo/blob/final-submission/docs/REPRODUCIBILITY_CHECKLIST.md). All preprocessing, calibration tokenization, and stage-handoff contracts are verified on CPU from an isolated clean checkout; independent end-to-end GPU retraining has not been executed.

## Key Limitations

- **Format-tolerant reversal:** Crediting unambiguous raw `\boxed{}` answers outside thinking channels on top of frozen relaxed grading lifts Stock BF16 from `68.31%` relaxed to `76.44%` vs `H3-QAT-4` `72.43%` (`-4.01 pp`). The strict-grader gain therefore does not establish a general improvement in reasoning ability.
- **Capability regressions:** `H3-QAT-4` trails Stock BF16 on AIME 2024–2026 (`27.04%` vs `38.89%` relaxed / `39.63%` format-tolerant) and MMLU-Pro-700 (`61.71%` vs `68.29%`). BFCL first-attempt gains (`90.00%` vs `84.00%`) largely reflect thinking-channel formatting compliance (conditional on compliance, all models tie near `90%`).
- **Single training lineage:** Trained on one seed (`seed=42`; three decoding seeds bound inference variance only). `Trained W4-4` (`~6.095 GB`) is a simpler alternative matching or slightly exceeding `H3-QAT-4` on math accuracy.

## License & Attribution

- **Model weights:** Retains the base model's **Apache-2.0** license (`google/gemma-4-E4B-it`, [Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license)).
- **Training framework:** Trained with [Halo](https://github.com/whitecircle/halo) (`1.3.0`, Halo License).
- **Code & third-party materials:** EdgeThink scripts and configs are Apache-2.0; full third-party attribution and dataset licenses are listed in [`NOTICE`](https://github.com/johannn05/halo/blob/final-submission/NOTICE).

Team lead: `@johannn05`
