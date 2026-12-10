# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-E4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, baseten
- Team lead: @johannn05
- Branch of the public fork that holds the final code: work

## What changed and why

EdgeThink formally freezes **`H3-QAT-4`** (`model.safetensors` SHA-256 `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`, `5,914,469,108` B serialized, `5.97 GiB` loaded, B200-verified) as its standalone competition flagship. Full inherited lineage on unmodified Halo 1.3.0 (`base_commit e4048dd7...`): `Stock BF16` → Stage 1 W4 SFT `conv_w4_23` (`350` steps on `shortest_natural_sft`) → Wave C PTQ fixed-affine calibration `H3-Affine-4` (`172` cal rows) → Stage 2 Wave D `H3-QAT-4` (`250` steps, `configs/edgethink/controls/sft_h3_qat_23_shortest_natural.yaml`; `600` cumulative gradient steps). It compresses `google/gemma-4-E4B-it` (`15.99 GB` BF16) to a `5.91 GB` checkpoint served natively on unmodified Halo vLLM 0.32.0 (`HummingLinearKernel` on 84 gate/up layers, `MarlinLinearKernel` on 174 attention/down layers, INT4 per-channel packed per-layer embeddings). All model-weight training and checkpoint selection are permanently closed (`G0 v5` and `G1 v4` archived as experimental controls; fresh H3 SMPO and offline privileged self-distillation retained as untested future work). This file remains a pre-publication draft (`final_review: false`) until Thursday's owner-operated 3-seed sealed evaluation, public HuggingFace links, sanitized trajectories, writeup, and X post are populated.

## Result

Pending Thursday owner-operated 3-seed standalone single-shot sealed evaluation (`MATH-500` + `AIME 2024-2026`) of frozen `H3-QAT-4` (`83f8829e...`) vs `google/gemma-4-E4B-it` on `RTX 6000 PRO` (zero test-time cloud LLM calls). No numerical headline is claimed here until populated in `competition/submission.yaml`.

## How to reproduce

```bash
# Final public command to be filled once flagship checkpoint and eval dataset are published:
# env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME=/tmp/edgethink_empty_hf \
#   python3 scripts/edgethink/reproduce_eval.py --base-model google/gemma-4-E4B-it --base-revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c --trained-model <PUBLIC_FLAGSHIP_REPO> --trained-revision <PUBLIC_MODEL_REV> --eval-dataset <PUBLIC_EVAL_DATASET> --eval-dataset-file eval/dev_math.jsonl --eval-dataset-revision <PUBLIC_DATASET_REV> --max-num-batched-tokens 16384 --anonymous --out-dir /tmp/edgethink_eval_out --seed 0 --report_to=none
```

Single GPU (`RTX 6000 PRO`), unmodified `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, zero additional packages, `--report_to=none`, outputs written strictly under `/tmp/...`.

## What it builds on

Pending final owner confirmation of `builds_on` entries (base model `google/gemma-4-E4B-it`, `whitecircle/halo` 1.3.0, and upstream open datasets audited in `docs/WAVE1_SUBMISSION_READINESS.md`).

## Limits

Frozen 710 development suites experienced adaptive selection across iterations; sealed public benchmarks (`MATH-500`, `AIME 2024-2026`) reduce dev selection bias without proving zero overfitting or zero upstream pretraining overlap. Inference-seed replication (`seeds 0, 1, 2`) is not training-seed replication. Constrained-memory tests are allocator-proxy measurements on a 96 GB RTX PRO 6000 rather than physical 8 GB or 12 GB consumer GPUs. Unconditional raw-prose likelihood exhibits an alignment tax relative to conditional worked-solution compression. `BasetenSandbox` has verified outbound HTTP egress (`network_isolated: false`), so all sandbox verification uses a fixed allowlisted dispatcher (zero arbitrary model code). Standalone checkpoint metrics are reported strictly separately from any post-freeze own-model adaptive or deterministic-verifier system.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @johannn05, 2026-12-02
