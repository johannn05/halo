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
- Branch of the public fork that holds the final code: `repro-check` (pre-final validation branch; `public/work` untouched; final judged branch confirmed by owner prior to `final_review: true`)

## What changed and why

EdgeThink compresses `google/gemma-4-E4B-it` (`15.993 GB` BF16) to permanently frozen flagship **`H3-QAT-4`** (`5.914 GB` serialized, `4.73 GiB` text-only loaded on physical RTX 5070 12 GB, `5.97 GiB` multimodal loaded on RTX PRO 6000; `model.safetensors` SHA-256 `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`) on unmodified Halo 1.3.0 (`base_commit e4048dd7cbbfbc71dacf58281fa0f9063675af9f`) and vLLM 0.32.0 via fixed-affine INT3 `g=32` `HummingLinearKernel` on 84 gate/up layers, live symmetric INT4 `g=64` `MarlinLinearKernel` on 174 attention/down layers, and per-channel INT4 per-layer embeddings (PLE, `1.3535 GiB` vs Google `5.2500 GiB`, `-3.90 GiB` / `-74.3%`). On physical RTX 5070 12 GB (native Halo/vLLM comparison acknowledging GGUF/llama.cpp/Ollama/MLX/mobile ecosystems), `H3-QAT-4` serves 2K/4K/8K with `32/32` reliability, `131.64 tok/s` (`c=1`), `436.54 tok/s` (`c=4`), `128/128` archived greedy parity, and zero CPU offload, while Google W4 QAT OOMs on matched 2K (`24.80 tok/s` 1K eager fallback) and Stock BF16 OOMs on both. Supporting contributions: own-model adaptive compute (`EdgeThink Core`) and deterministic `BasetenSandbox` verification (`EdgeThink Verified`, `V3-A`). Pre-publication state (`final_review: false`); new weight training, S6, RTX 5060, GGUF, and Docker troubleshooting are permanently closed.

## Result

Five-arm standalone single-shot 3-seed owner-scored sealed `MATH-500` (`500`) + `AIME 2024-2026` (`90`) evaluation (`8,850` completions on `RTX 6000 PRO`, `temp=1.0`, `top_p=0.95`, `top_k=64`, `max_tokens=6144`, `enable_thinking=True`): **`H3-QAT-4` `70.45%` strict / `72.15%` relaxed** (`MATH-500` `78.27%`/`80.27%`, `AIME` `27.04%`/`27.04%`) vs **`Stock BF16` `61.13%` / `68.31%`** (`+9.32 pp` strict `p_holm < 0.0018`, `+3.84 pp` relaxed `p_holm=0.0130`; `MATH-500` `+11.73 pp` / `+6.67 pp`; `AIME` relaxed `-11.85 pp`) and **`Google W4 QAT` `46.67%` / `69.83%`**. Post-hoc matched W4-4 attribution at fixed nominal W4 decoder + INT4 PLE compares **`Trained W4-4` (`~6.095 GB`, `71.13%` / `73.45%`, `MATH-500` `79.00%` / `81.40%`)** against **`Untrained Stock W4-4` (`52.15%` / `67.74%`, `MATH-500` `57.27%` / `74.73%`)**: `+18.98 pp` strict / `+5.71 pp` relaxed 3-seed (`+19.322` / `+6.780 pp` Seed-0; `MATH-500` `+21.73` / `+6.67 pp` 3-seed, `p_holm=0.0024`). On paired `S2` MMLU-Pro-700 K=1, `Trained W4-8` (`~7.504 GB`, `428/700 = 61.14%`) did not outperform `H3-QAT-4` (`~5.914 GB`, `432/700 = 61.71%`; delta `-0.57 pp [-3.86, +2.71]`, McNemar `p=0.797102`; not equivalence/non-inferiority; H3 remains flagship while trailing `Stock BF16` `68.29%` by `-6.58 pp`).

## How to reproduce

```bash
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME=/tmp/edgethink_empty_hf \
  python3 scripts/edgethink/reproduce_eval.py --suite math590_public \
  --base-model google/gemma-4-E4B-it --base-revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c \
  --trained-model johannn05/edgethink-gemma4-e4b-h3-qat-4 --trained-revision eaad65b60fe31dfd12a1c01374808e6a6cc85571 \
  --seeds 0 --concurrency 64 --anonymous --out-dir /tmp/edgethink_eval_out --report_to=none
```

Pass `--seeds 0 1 2` (or `--seeds 0,1,2`) for full 3-seed reproduction, `--suite math500_public` for standalone `HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` (`test.jsonl` SHA-256 `35dc4108...` + item-order & prompt-set verification), or `--suite smoke_math_60` for the secondary 60-item integration check. Runs on `1x RTX 6000 PRO` in unmodified `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (`vllm serve <model> --port 8000 --served-model-name edgethink-eval --dtype bfloat16 --max-model-len 16384 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.85 --enable-prefix-caching --revision <rev>`), zero additional packages, `--report_to=none`, outputs strictly under `/tmp/...`, reporting original frozen strict/relaxed SymPy scores alongside a separately labeled zero-`eval` safe-numeric sensitivity diagnostic.

## What it builds on

Pending final owner confirmation of `builds_on` entries in `competition/submission.yaml` (`google/gemma-4-E4B-it`, `whitecircle/halo` 1.3.0, and audited public upstream datasets).

## Limits

Single training-seed replication only (3 decoding seeds bound inference variance). Sealed `AIME 2024-2026` relaxed accuracy drops from `Stock BF16` `38.89%` to `Untrained W4-4` `28.89%`, `Trained W4-4` `29.26%`, and `H3-QAT-4` `27.04%` (`-11.85 pp` vs BF16, `p_holm < 0.0018`). `S2` MMLU-Pro-700 trails `Stock BF16` (`-6.58 pp`) and `Google W4 QAT` (`65.43%`); paired `Trained W4-8` (`61.14%`, `p=0.797102`) neither recovers the deficit nor establishes equivalence/non-inferiority. `Trained W4-4` (`~0.18–0.19 GB` larger) matches/exceeds H3 sealed math accuracy. Strict-minus-relaxed deltas are descriptive accounting, not causal decomposition. Public `MATH-500` contamination audit (`0/4,612` train, `0/172` cal, `1/137` held-out test) and historical owner adjudication (`0` genuine duplicates, `3` template-similarity flags) cannot prove universal absence of pretraining overlap. Public reproduction suite is not yet established as identical to the archived owner-sealed protocol. Physical RTX 5070 12 GB validation is strictly a native Halo/vLLM comparison acknowledging GGUF/llama.cpp/Ollama/MLX/mobile ecosystems (`5.31x` vs Google W4 fallback is cross-configuration; BF16 OOM'd so no RTX 5070 BF16 speedup ratio is claimed). Adaptive CLI `18/18` live pass ran on HF Jobs RTX PRO 6000 (not physical RTX 5070; original failed RTX 5070 CLI smoke preserved). `BasetenSandbox` permits outbound HTTP egress (`network_isolated: false`), so supporting verification runs through a fixed allowlisted dispatcher with zero arbitrary model code.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @johannn05, 2026-12-02
