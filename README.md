# EdgeThink — Where the Bits Go

Mixed-precision quantization and quantization-aware training of Gemma 4 E4B, investigating what information is lost through compression and what further training can recover.

Developed for the White Circle Halo competition.

[Research writeup](https://huggingface.co/spaces/johannn05/where-the-bits-go) · [Model](https://huggingface.co/johannn05/edgethink-gemma4-e4b-h3-qat-4) · [Dataset](https://huggingface.co/datasets/johannn05/edgethink-gemma4-e4b-datasets)

## Overview

EdgeThink compresses Gemma 4 E4B from 15.99 GB to 5.91 GB through mixed INT3/INT4 quantization, activation-weighted calibration and quantization-aware training.

The final checkpoint runs on unmodified vLLM on a 12 GB RTX 5070, supporting an 8K context with four concurrent requests without CPU offloading.

Rather than optimizing compression alone, this project investigates the relationship between numerical precision, training, model capabilities and evaluation reliability.

## Key findings

- **63% smaller checkpoint** than the original BF16 model.
- **97% of the GPU parameter-memory savings** against Google's 4-bit release comes from per-layer embeddings and eliminating a separate vocabulary head in the tested runtime.
- **3.07 percentage points recovered on MATH-500** through training at matched 4-bit precision under format-tolerant grading.
- **436.5 tokens/second** aggregate throughput on an RTX 5070 with four concurrent requests and an 8K context configuration.
- Improved first-attempt tool-calling reliability, alongside measurable regressions in harder mathematics and general knowledge.

## Results

| Measurement | Gemma BF16 | Google W4 | EdgeThink |
|---|---:|---:|---:|
| Checkpoint size | 15.99 GB | 11.51 GB | **5.91 GB** |
| Text GPU parameter inventory | 13.90 GiB | 9.83 GiB | **4.52 GiB** |
| Math — strict | 61.13% | 46.67% | **70.45%** |
| Math — format-tolerant | **76.44%** | 71.86% | 72.43% |
| MATH-500 — format-tolerant | **83.07%** | 78.47% | 80.60% |
| AIME — format-tolerant | **39.63%** | 35.19% | 27.04% |
| MMLU-Pro | **68.29%** | 65.43% | 61.71% |
| IFEval | 78.90% | **79.82%** | 79.51% |
| BFCL — first attempt | 84.00% | 85.67% | **90.00%** |

Math results cover 590 problems across three sampling seeds. Strict accuracy is the submitted competition objective. Format-tolerant accuracy is a separate post-hoc sensitivity analysis. The BF16 text parameter inventory is calculated, not a measured load on the RTX 5070.

The full experimental analysis, statistical intervals and limitations are available in the [research writeup](https://huggingface.co/spaces/johannn05/where-the-bits-go).

## Method

The final checkpoint is produced through four stages:

1. **Quantization-aware training:** 350 steps with symmetric 4-bit decoder weights, group size 64.
2. **Mixed-precision calibration:** activation-weighted affine INT3 quantization of 84 gate and up projection matrices, group size 32.
3. **Recovery training:** 250 additional steps with fixed INT3 scales and zero points.
4. **Export:** dense INT3 packing and INT4 per-layer embedding quantization, group size 128, for deployment on stock vLLM.

Training uses 4,612 examples covering mathematics, instruction following, function calling and general conversation, with a separate 172-example calibration set.

## Reproduction

### Evaluation

Run the following command inside the official Halo serving environment:

```bash
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN \
  -u HF_HUB_TOKEN -u BASETEN_API_KEY \
  HF_HOME=/tmp/empty_hf \
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  python3 -u scripts/edgethink/reproduce_eval.py \
  --suite math590_public \
  --base-model google/gemma-4-E4B-it \
  --base-revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c \
  --trained-model johannn05/edgethink-gemma4-e4b-h3-qat-4 \
  --trained-revision eaad65b60fe31dfd12a1c01374808e6a6cc85571 \
  --seeds 0,1,2 \
  --concurrency 64 \
  --anonymous \
  --out-dir /tmp/edgethink_eval_out \
  --report_to=none
```

This evaluates both checkpoints on the same 590 math problems using identical sampling settings across three seeds.

An anonymous clean-checkout run covering both checkpoints and all 590 problems completed in 18 minutes on a single seed. To reproduce that run, replace `--seeds 0,1,2` with `--seeds 0`.

The three-seed evaluation is recorded in the competition manifest. The clean-checkout verification used seed 0 at [commit `1b22d553`](https://github.com/johannn05/halo/tree/1b22d553bd064e9eeb96f4f828e935c6e828973c).

### Training

The complete four-stage training workflow is orchestrated by [`scripts/edgethink/retrain_h3.sh`](scripts/edgethink/retrain_h3.sh).

For Hugging Face Jobs, set `HF_BUCKET` to your own output bucket:

```bash
export HF_BUCKET="your-hf-user/your-private-bucket"
bash scripts/edgethink/retrain_h3.sh
```

The workflow reconstructs the training dataset, tokenizes the calibration examples, reconstructs the behavioral screening dataset and propagates intermediate artifact hashes between stages.

| Setting | Value |
|---|---|
| Training seed | 42 |
| Stage 1 | 350 optimizer steps |
| Stage 3 | 250 optimizer steps |
| Training hardware | NVIDIA H200 |
| Calibration and export | NVIDIA RTX PRO 6000 |
| Calibration examples | 172 |
| Training examples | 4,612 |

Both local execution and Hugging Face Jobs are supported. See the [reproducibility checklist](docs/REPRODUCIBILITY_CHECKLIST.md) for infrastructure requirements, local execution and configuration details.

Dataset reconstruction, calibration tokenization and behavioral screening data reconstruction have been verified from an isolated clean checkout. The stage handoffs were checked with CPU preflight tests and synthetic fixtures. Independent end-to-end GPU retraining has not been performed. The original math-generation checkpoint is not published, but its selected training traces are released for direct retraining.

### Pinned artifacts and environments

| Artifact | Revision |
|---|---|
| [Base model](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) | `4ecc2ba6` |
| [Google W4 baseline](https://huggingface.co/google/gemma-4-E4B-it-qat-w4a16-ct/tree/6cd26aaa2357fb2bad8c51699a7558a4d1a965bb) | `6cd26aaa` |
| [EdgeThink checkpoint](https://huggingface.co/johannn05/edgethink-gemma4-e4b-h3-qat-4/tree/eaad65b60fe31dfd12a1c01374808e6a6cc85571) | `eaad65b6` |
| [Training dataset](https://huggingface.co/datasets/johannn05/edgethink-gemma4-e4b-datasets/tree/b2af0a98947e03bc8df7c3d016f6dd23163c15e7) | `b2af0a98` |
| Halo | `1.3.0` |
| vLLM | `0.32.0` |

Official container images:

```text
public.ecr.aws/whitecircle/halo:hopper-1.3.0
public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
```

Full revisions and evaluation settings are recorded in [`competition/submission.yaml`](competition/submission.yaml).

## Repository structure

| Path | Contents |
|---|---|
| `scripts/edgethink/` | Training, quantization, packing and reproduction |
| `configs/edgethink/` | Experiment and training configurations |
| `evaluation/` | Evaluation infrastructure |
| `manifests/` | Pinned artifact and dataset manifests |
| `logs/` | Experimental evidence and verification reports |
| `docs/` | Technical and reproducibility documentation |
| `competition/` | Halo submission configuration |

## Limitations

Compression does not preserve every capability equally. The final checkpoint underperforms the BF16 baseline on AIME and MMLU-Pro.

The apparent aggregate mathematical improvement under the frozen competition grader reverses under format-tolerant scoring. The results therefore do not establish a general improvement in reasoning ability.

Training was conducted using one training seed. Independent retraining and evaluation on fresh problems are needed to establish generalization.

## Artifacts

- [Model checkpoint](https://huggingface.co/johannn05/edgethink-gemma4-e4b-h3-qat-4)
- [Training and evaluation datasets](https://huggingface.co/datasets/johannn05/edgethink-gemma4-e4b-datasets)
- [Interactive research writeup](https://huggingface.co/spaces/johannn05/where-the-bits-go)
- [Sanitized trajectories](https://huggingface.co/datasets/johannn05/edgethink-gemma4-e4b-datasets/resolve/a978af888b577ac6f06265be415d8c2195213f36/trajectories/edgethink_trajectories_sanitized_v2.tar.gz)
- [Reproducibility checklist](docs/REPRODUCIBILITY_CHECKLIST.md)
- [Competition manifest](competition/submission.yaml)

## Licensing

Project-specific code is released under Apache-2.0. Halo components retain their original license. Model weights and third-party datasets remain subject to their respective licenses.

See [`NOTICE`](NOTICE) for attribution and third-party materials, and [`docs/HALO_UPSTREAM_README.md`](docs/HALO_UPSTREAM_README.md) for the original upstream Halo competition README.

---

Johann Abraham · December 2026

Team lead: [@johannn05](https://github.com/johannn05)
