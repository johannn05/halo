# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma` (Solo entry, Team lead: `@johannn05`)
- Model: `google/gemma-4-E4B-it` (`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`)
- Best-use tracks: `modal`, `baseten`
- Public research writeup: `https://huggingface.co/spaces/johannn05/where-the-bits-go`
- Public X announcement: `https://x.com/cruyffian/status/2132351039273926858`
- Branch of the public fork that holds the final code: `final-submission` (`final_review: true`)

## What changed and why

EdgeThink compresses `google/gemma-4-E4B-it` (`15.993 GB` serialized BF16; `14.0035 GiB` serialized text tensors; `13.9009 GiB` active text GPU parameter inventory excluding `0.1025 GiB` / `54` unused KV-shared tensors) to permanently frozen flagship **`H3-QAT-4`** (`5.914 GB` serialized, `4.5229 GiB` text GPU params, `4.73 GiB` text-only loaded on physical RTX 5070 12 GB, `5.97 GiB` multimodal loaded on RTX PRO 6000; `johannn05/edgethink-gemma4-e4b-h3-qat-4@eaad65b60fe31dfd12a1c01374808e6a6cc85571`, `model.safetensors` SHA-256 `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`) on unmodified Halo 1.3.0 (`base_commit e4048dd7cbbfbc71dacf58281fa0f9063675af9f`) and vLLM 0.32.0 via fixed-affine INT3 `g=32` `HummingLinearKernel` on 84 gate/up layers, live symmetric INT4 `g=64` `MarlinLinearKernel` on 174 attention/down layers, and per-channel INT4 per-layer embeddings (PLE, `1.3535 GiB` vs Google `5.2500 GiB`, `-3.90 GiB` / `-74.3%`). On physical RTX 5070 12 GB (native Halo/vLLM comparison acknowledging GGUF/llama.cpp/Ollama/MLX/mobile ecosystems), `H3-QAT-4` serves 2K/4K/8K with `32/32` reliability, `131.64 tok/s` (`c=1`), `436.54 tok/s` (`c=4`), `128/128` archived greedy parity, and zero CPU offload, while Google W4 QAT OOMs on matched 2K (`24.80 tok/s` 1K eager fallback) and Stock BF16 OOMs on both. Supporting contributions: own-model adaptive compute (`EdgeThink Core`) and deterministic `BasetenSandbox` verification (`EdgeThink Verified`, `V3-A`).

## Result

- **Primary Frozen 3-Seed Sealed Math (`MATH-500` 500 + `AIME 2024-2026` 90, `8,850` completions, `RTX 6000 PRO`, `temp=1.0`, `top_p=0.95`, `top_k=64`, `max_tokens=6144`, `enable_thinking=True`):** `H3-QAT-4` **`70.45%` strict / `72.15%` relaxed** (`MATH-500` `78.27%`/`80.27%`, `AIME` `27.04%`/`27.04%`) vs `Stock BF16` **`61.13%` / `68.31%`** (`+9.32 pp` strict `p_holm < 0.0018`, `+3.84 pp` relaxed `p_holm=0.0130`; `AIME` relaxed `-11.85 pp`) and `Google W4 QAT` `46.67%` / `69.83%`.
- **Format-Tolerant Raw-Boxed Sensitivity (Separately Labeled):** Crediting unambiguous raw `\boxed{}` answers outside thinking channels on top of frozen relaxed grading lifts `Stock BF16` from `68.31%` relaxed to `76.44%` Overall-590 vs `H3-QAT-4` `72.15%` → `72.43%` (`-4.01 pp`), while matched-precision `Trained W4-4` vs `Untrained Stock W4-4` persists on `MATH-500` from `78.80%` to `81.87%` (`+3.07 pp`; frozen strict `57.27%` → `79.00%`, Overall-590 strict `52.15%` → `71.13%`).
- **Separate Anonymous Live Seed-0 Validations (zero tokens):** P3 `math590_public` on `1b22d553` (`18.00 min`): `H3-QAT-4` `71.19%`/`72.88%` vs `Stock BF16` `63.56%`/`70.85%` (`+7.63 pp` strict; `AIME` relaxed `-16.67 pp`); Attempt 2 `MATH-500` (`14.97 min`): `78.00%`/`80.00%` vs `69.80%`/`76.20%`.
- **General Retention (`S2` MMLU-Pro-700 `K=1`):** `H3-QAT-4` `61.71%` trails `Stock BF16` `68.29%` (`-6.58 pp`) and `Google W4 QAT` `65.43%`; paired `Trained W4-8` (`~7.504 GB`, `61.14%`, McNemar `p=0.797102`) did not outperform `H3-QAT-4`.

## How to reproduce

```bash
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HUB_TOKEN -u BASETEN_API_KEY \
  HF_HOME=/tmp/empty_hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  python3 -u scripts/edgethink/reproduce_eval.py --suite math590_public \
  --base-model google/gemma-4-E4B-it --base-revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c \
  --trained-model johannn05/edgethink-gemma4-e4b-h3-qat-4 --trained-revision eaad65b60fe31dfd12a1c01374808e6a6cc85571 \
  --seeds 0,1,2 --concurrency 64 --anonymous --out-dir /tmp/edgethink_eval_out --report_to=none
```

Runs inside unmodified `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on `1x RTX 6000 PRO` (`--report_to=none`, outputs under `/tmp/...`). Single-model `finetune.eval_command` evaluates any `--model`/`--revision` under identical sampling (`~18-20 min` per model across 3 seeds). Four-stage retraining from `johannn05/edgethink-gemma4-e4b-datasets@b2af0a98947e03bc8df7c3d016f6dd23163c15e7` (with automated dataset reconstruction, byte-exact calibration tokenization, screen reconstruction, and SHA-256 propagation; also supports `MODE=local` without a bucket): `HF_BUCKET="your-hf-user/your-private-bucket" bash scripts/edgethink/retrain_h3.sh`.

## What it builds on

Built on `google/gemma-4-E4B-it` (Apache-2.0), unmodified `whitecircle/halo` 1.3.0 (Halo License), `vLLM 0.32.0` / `compressed-tensors 0.17.0` / `FlashInfer 0.7.0.post1` / `SymPy 1.14.0`, public prompt sources (`DeepScaleR-Preview-Dataset`, `hermes-function-calling-v1`, `tulu-3-sft-personas-instruction-following`, `ultrachat_200k`), public eval suites (`MATH-500`, `AIME 2024-2026`, `MMLU-Pro`, `IFEval`, `BFCL`, `Omni-MATH`, `TheoremQA`, `Nemotron-Science-v1`, `OpenR1-Math-220k`), and adapted published diagnostics (Lotfi et al., Jin et al., LACONIC); full versions and licenses in `NOTICE` and `competition/submission.yaml`.

## Limits

One training seed (`seed=42`; 3 decoding seeds bound inference variance only; independent end-to-end GPU retraining unverified). Format-tolerant sensitivity reverses Overall-590 vs Stock BF16 (`-4.01 pp`), and Shapley decomposition attributes `+9.07 pp` (`+136%`) of H3's MATH-500 relaxed gain over BF16 to extractability. `AIME 2024-2026` relaxed drops `-11.85 pp` (`27.04%` vs `38.89%`) and `MMLU-Pro-700` drops `-6.58 pp` (`61.71%` vs `68.29%`). `Trained W4-4` (`~0.18-0.19 GB` larger) matches/exceeds H3 sealed math accuracy. Regenerating historical Pilot B1 step 600 math rollouts depends on unpublished intermediate weights, though all 1,419 traces are published verbatim for direct retraining. Public `MATH-500` audit (`0/4,612` train, `0/172` cal, `1/137` held-out test template hit) cannot rule out pretraining overlap. RTX 5070 testing is native Halo/vLLM only (`5.31x` vs Google W4 is cross-configuration; BF16 OOM'd). `BasetenSandbox` allows outbound HTTP (`network_isolated: false`), mitigated by a fixed allowlisted dispatcher.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @johannn05, 2026-12-02
