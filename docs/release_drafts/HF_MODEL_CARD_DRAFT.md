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

# EdgeThink — Frozen Standalone Flagship `H3-QAT-4` (Native Hybrid INT3/INT4 Gemma 4 E4B)

> **Competition Notice:** This model checkpoint was trained and packaged **for the White Circle Halo Competition (`ft-gemma` track)** using unmodified **Halo 1.3.0** (`DistributedSFTTrainer` + `AdamWBF16`, pinned `base_commit e4048dd7cbbfbc71dacf58281fa0f9063675af9f`) and serves natively on unmodified **Halo `vllm-0.32.0-1.3.0`** (`compressed-tensors 0.17.0`).
> **Freeze Status:** **Permanently frozen flagship (`H3-QAT-4`)** (`johannn05/edgethink-gemma4-e4b-h3-qat-4@eaad65b60fe31dfd12a1c01374808e6a6cc85571`; `model.safetensors` SHA-256 `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`). All new training, QAT, SFT, RL, checkpoint selection, and flagship switching are permanently closed. Any subsequent repository commit on this Hub repo is strictly metadata-only (`README.md`); weights at revision `eaad65b60fe31dfd12a1c01374808e6a6cc85571` are never modified or re-uploaded.
> **Public Scientific Writeup:** `[PENDING FINAL WRITEUP URL — INSERT BEFORE METADATA-ONLY README UPLOAD]`
> **Code Repository:** `https://github.com/johannn05/halo` (Team lead: `@johannn05`)

---

## 1. Model Identity & Architecture

`H3-QAT-4` compresses [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (pinned revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, `15,992,595,884` B / `~15.993 GB` serialized BF16) to **`5,914,469,108` B (`~5.914 GB` / `5.508 GiB`) serialized** (**`4.73 GiB`** vLLM text-only loaded on physical RTX 5070 12 GB; **`5.73–5.97 GiB`** multimodal loaded on RTX PRO 6000) using native unmodified `compressed-tensors` kernels with zero custom CUDA kernels or runtime forks:

| Artifact / Pipeline Field | Exact Verified Value |
|---|---|
| Checkpoint Name | `H3-QAT-4` (`h3_qat_ple_int4`) — Permanently Frozen Flagship |
| Public HF Repo & Pinned Weight Revision | `johannn05/edgethink-gemma4-e4b-h3-qat-4@eaad65b60fe31dfd12a1c01374808e6a6cc85571` |
| Base Model & Immutable Revision | `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` |
| Training & Serving Environment | Unmodified **Halo 1.3.0** (`public.ecr.aws/whitecircle/halo:hopper-1.3.0` / `vllm-0.32.0-1.3.0`; `vllm 0.32.0`, `torch 2.13.0+cu130`, `CUDA 13.0.2`, `compressed-tensors 0.17.0`, `humming 0.1.17`, `flashinfer 0.7.0.post1`) |
| Four-Stage Post-Training & Quantization Pipeline | (1) Stage-1 `conv_w4_23` live symmetric W4 `g=64` STE SFT (`350` steps on `shortest_natural_sft`, master `acb4226f...`) → (2) Wave C activation-weighted fixed-affine INT3 `g=32` PTQ calibration (`172` calibration rows, grid `3049efa3...`) → (3) Stage-2 Wave D `h3_qat_23` hybrid QAT (`250` steps on `shortest_natural_sft`, `84` fixed INT3 + `174` live INT4 STE, master `c109dac1...`; `600` cumulative gradient steps) → (4) Final packing with per-channel INT4 PLE (`g=128`) |
| Packed `model.safetensors` SHA-256 | `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3` |
| Served Decoder Linear Parity SHA-256 | `441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe` |
| Serialized Full-Model Size | `5,914,469,108` B (`~5.914 GB` / `5.508 GiB`) |
| Runtime Model Loaded Memory | `4.73 GiB` text-only loaded (physical RTX 5070 12 GB, `4.5229 GiB` GPU params); `5.73 GiB` (multimodal, 4K batch) / `5.97 GiB` (multimodal, 16K batch) on RTX PRO 6000 |
| Precision Layout & Native vLLM Kernels | `84` MLP `gate_proj`/`up_proj` (`56.6%` decoder linear params): fixed asymmetric affine **INT3 (`g=32`)** via `HummingLinearKernel`; `174` attention (`q/k/v/o`) + `down_proj`: symmetric **INT4 (`g=64`)** via `MarlinLinearKernel` (`3.879` effective decoder bpw); Per-Layer Embeddings (PLE): per-channel **INT4 (`g=128`)** via `CompressedTensorsEmbeddingWNA16Int`; `1,818` non-PLE non-decoder tensors bit-identical to Stock BF16 |
| Cross-Architecture Verification | Verified on NVIDIA **RTX 5070 12 GB (`sm_120`)**, **RTX PRO 6000 (`sm_120`)**, and **B200 (`sm_100`)** (`8/8` / `128/128` archived greedy token parity across `sm_120`/`sm_100`; `99.01%` top-1 logit agreement on B200) |

---

## 2. Intended Users & Ecosystem Scope

- **Intended User:** Developers and researchers seeking **native vLLM serving and demonstrated concurrent inference on a physical 12 GB consumer GPU** (e.g., NVIDIA RTX 5070 12 GB) within the Halo / `compressed-tensors` / vLLM stack with zero CPU parameter offload.
- **Ecosystem Scope Acknowledgment:** `GGUF`, `llama.cpp`, `Ollama`, `MLX`, Google's official GGUF QAT, and mobile-specific quantization ecosystems offer distinct deployment trade-offs and are **outside the comparative scope** of this submission. We do **not** claim superiority over those ecosystems, do **not** claim the globally smallest Gemma checkpoint, and do **not** claim first consumer GPU deployment.

---

## 3. Verified Physical RTX 5070 12 GB Deployment (Native Halo / vLLM 0.32.0)

Verified on a physical **NVIDIA GeForce RTX 5070 12 GB** (`12,227 MiB` total VRAM, `sm_120`, host driver `620.70.06`, unmodified `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, text-only `limit_mm_per_prompt={"image":0,"video":0,"audio":0}`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `VLLM_ENABLE_CUDA_COMPATIBILITY=0`, **`cpu_offload_gb=0` / `cpu_param_count=0` in all measured configurations**; canonical report: `logs/rtx5070_physical_deployment_report.json`):

| Model Arm | Configuration | Status | Loaded Model (GiB) | Steady VRAM (MiB) | Peak VRAM (MiB) | KV Cache Tokens | Decode Throughput | Notes & Verification |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`H3-QAT-4`** | `ctx2048_c1_rel32` (compiled CUDA graph) | **PASS** | **`4.73`** | `8,688` | `8,942` | `46,294` | **`131.64 tok/s`** (`c=1`) | **`32/32` reliability** (`138.04 tok/s`); **`128/128` (`8/8`) archived greedy parity** (`max_abs_lp_diff = 0.0385` vs RTX PRO 6000 / `0.0457` vs B200); `0` CPU offload |
| **`H3-QAT-4`** | `ctx4096_c1` (compiled CUDA graph) | **PASS** | **`4.73`** | `9,186` | `9,460` | `76,144` | **`132.99 tok/s`** (`c=1`) | `p50 = 0.952 s`, near-context check PASS, `0` CPU offload |
| **`H3-QAT-4`** | `ctx8192_c4` (compiled CUDA graph, `c=4`) | **PASS** | **`4.73`** | `9,200` | `9,458` | `109,774` | **`436.54 tok/s`** (`c=4` agg.) | `1.894 s` `c=4` wall, near-context check PASS, `0` CPU offload |
| `Google W4 QAT` | `ctx2048_c1` (matched) | **OOM** | `10.04` | — | `11,526` | `0` | — | `torch._inductor` CUDA OOM trying to allocate `5.25 GiB` with `1.10 GiB` free |
| `Google W4 QAT` | `mvc_ctx1024_eager_c1` (`enforce_eager=True`, `0.5 GiB` KV) | **PASS** | `10.03` | `11,386` | `11,526` | `9,157` | `24.80 tok/s` (`c=1`) | Minimal eager fallback required to avoid OOM; `0` CPU offload |
| `Stock BF16` | `ctx2048_c1` & `mvc_ctx1024_eager_c1` | **OOM** | — | — | `11,760` | `0` | — | `torch.OutOfMemoryError` during weight allocation in both tested physical configs |

> **Critical Throughput Comparison Guardrails:**
> 1. The **`5.31×`** throughput ratio (`131.64` vs `24.80 tok/s`) between `H3-QAT-4` (`ctx2048_c1`, compiled + CUDA graphs) and `Google W4 QAT` (`mvc_ctx1024_eager_c1`, eager fallback required after matched 2K OOM) is a **CROSS-CONFIGURATION comparison**, **NOT** a matched kernel speedup.
> 2. **No measured physical RTX 5070 throughput ratio against `Stock BF16` exists** because `Stock BF16` failed to serve (OOM) in both tested physical RTX 5070 configurations.
> 3. Throughput comparisons against `Stock BF16` come exclusively from **1× NVIDIA RTX PRO 6000 (96 GB)** server hardware where both models fit in VRAM: `1.74×–1.82×` on the 64-prompt plain serving benchmark (`213.2 tok/s` `c=1`, `2,798.1 tok/s` `c=32`), `1.54×` on `Final-300` `B2` (`3,628` vs `2,362 tok/s`), `1.47×` on `S2 MMLU-Pro-700` (`3,652.3` vs `2,478.6 tok/s`), and `1.45×` on `S4 AdvMath-200` (`3,156.9` vs `2,184.3 tok/s`).

---

## 4. Reconciled PLE & Weight-Memory Accounting

Public `model.safetensors` headers and runtime GPU parameter inspection strictly separate serialized full checkpoint size, omitted multimodal tensors, text-only GPU parameter inventory, vLLM loaded model memory, steady-state VRAM, and peak runtime VRAM (including KV-cache and runtime activation/CUDA-graph overhead):

| Memory Layer (Strict Distinction) | `H3-QAT-4` | `Google W4 QAT` | `Stock BF16` | Exact Reconciliation Mechanism |
|---|---:|---:|---:|---|
| **Serialized full checkpoint** (`model.safetensors`) | `~5.914 GB` (`5.508 GiB`) | `~11.514 GB` (`10.723 GiB`) | `~15.993 GB` (`14.894 GiB`) | Includes all text + multimodal tensors on disk |
| **Omitted multimodal tensors (text-only mode)** | `0.8905 GiB` (`1,411` tensors) | `0.8905 GiB` (`1,411` tensors) | `0.8905 GiB` (`1,411` tensors) | Skipped BF16 vision (`0.3154 GiB`, `659` tensors) + audio (`0.5751 GiB`, `752` tensors) under `limit_mm_per_prompt={0}` |
| **Per-Layer Embeddings (PLE)** | **`1.3535 GiB`** (INT4 `g=128`) | `5.2500 GiB` (BF16) | `5.2500 GiB` (BF16) | **PLE difference: `3.8965 GiB` (`~3.90 GiB`, `-74.22%` / `~74.3%`)** |
| **Text-only serialized payload (excl. MM)** | `4.6174 GiB` | `9.8323 GiB` | `14.0035 GiB` | Serialized payload minus `0.8905 GiB` vision/audio (H3 & BF16 retain `0.1025 GiB` / 54 unused KV-shared tensors skipped by vLLM) |
| **Text-only GPU parameter inventory (`gpu_inspect`)** | `4.5229 GiB` | `9.8323 GiB` | `13.9009 GiB` *(component-derived; OOM on 5070)* | Live CUDA parameters (`cpu_param_count=0`). `5.3094 GiB` savings vs Google W4 = `3.8965 GiB` INT4 PLE + `1.2500 GiB` untied BF16 `lm_head.weight` in Google W4 + `0.1629 GiB` net decoder/proj diffs (`0 B` residual; `logs/supplemental_checkpoint_memory_reconciliation.json`) |
| **vLLM text-only loaded memory (RTX 5070)** | **`4.73 GiB`** | `10.03–10.04 GiB` | OOM | Text-only params + `~0.20 GiB` model-runner buffers |
| **vLLM multimodal loaded memory (RTX PRO 6000)** | `5.73` (4K batch) / `5.97 GiB` (16K) | `11.08` (4K) / `11.32 GiB` (16K) | `15.36 GiB` (16K) | Adds `0.8905 GiB` vision/audio + `~0.11–0.16 GiB` (4K) or `+0.24–0.57 GiB` (16K) encoder/batch cache |
| **Physical RTX 5070 steady / peak VRAM** | `8,688–9,200` / `8,942–9,460 MiB` | `11,386` / `11,526 MiB` (MVC eager) | OOM (`11,760 MiB`) | Model loaded + explicit KV cache (`2.5` or `3.0 GiB` H3; `0.5 GiB` Google W4 MVC) + CUDA graphs/runtime overhead |

---

## 5. Runnable Physical RTX 5070 12 GB Deployment Command

Verified against the archived successful `vllm serve` invocation on physical **NVIDIA GeForce RTX 5070 12 GB** (`vllm_serve_tail.log`, `8,720 MiB` steady VRAM, `enforce_eager=False` compiled CUDA graphs, `cpu_offload_gb=0`) inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
vllm serve johannn05/edgethink-gemma4-e4b-h3-qat-4 \
  --revision eaad65b60fe31dfd12a1c01374808e6a6cc85571 \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name johannn05/edgethink-gemma4-e4b-h3-qat-4 \
  --dtype bfloat16 \
  --max-model-len 2048 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 4 \
  --kv-cache-memory-bytes 2684354560 \
  --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' \
  --cpu-offload-gb 0
```

*For the verified physical RTX 5070 `4K` (`ctx4096_c1`) and `8K concurrency-4` (`ctx8192_c4`) offline `vllm.LLM` configurations (`logs/rtx5070_physical_deployment_report.json`), KV cache was sized to `3,221,225,472` bytes (`3.0 GiB`), `max_model_len` to `4096` or `8192`, `max_num_seqs` to `1` or `4`, `max_num_batched_tokens` to `1024`, `enforce_eager=False`, `cudagraph_capture_sizes=(1,)` or `(1, 2, 4)`, `cpu_offload_gb=0`, and `limit_mm_per_prompt={"image":0,"video":0,"audio":0}`.*

---

## 6. Evaluation Results (Standalone Checkpoint Only)

### A. Final Five-Arm Sealed Mathematics (`MATH-500` + `AIME 2024–2026`, `8,850` Completions)

Standalone single-shot (`K=1`, `1` training seed × `3` decoding seeds `0, 1, 2`, `5` arms × `590` prompts × `3` seeds = `8,850` completions, RTX PRO 6000, `temp=1.0`, `top_p=0.95`, `top_k=64`, `max_tokens=6144`, `enable_thinking=True`; `logs/sealed_5arm_summary_sanitized.json`):

| Model | Serialized Size | Overall-590 Strict | Overall-590 Relaxed | MATH-500 Strict | MATH-500 Relaxed | AIME Strict | AIME Relaxed | E2E GPU-s / Strict Correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stock BF16` | `~15.993 GB` | `61.13%` | `68.31%` | `66.53%` | `73.60%` | **`31.11%`** | **`38.89%`** | `1.1183 s` |
| `Google W4 QAT` | `~11.514 GB` | `46.67%` | `69.83%` | `52.60%` | `76.07%` | `13.70%` | `35.19%` | `1.4576 s` |
| `Untrained Stock W4-4` *(post-hoc)* | `~6.095 GB` | `52.15%` | `67.74%` | `57.27%` | `74.73%` | `23.70%` | `28.89%` | `1.2293 s` |
| `Trained W4-4` *(strongest internal control)* | `~6.095 GB` | `71.13%` | `73.45%` | `79.00%` | `81.40%` | `27.41%` | `29.26%` | `0.9237 s` |
| **`H3-QAT-4` (Frozen Flagship)** | **`~5.914 GB`** | **`70.45%`** | **`72.15%`** | **`78.27%`** | **`80.27%`** | `27.04%` | `27.04%` | **`0.8589 s`** |

- **`H3-QAT-4` vs `Stock BF16` (Original Primary 4-Arm Family, `m=9`, 3 decoding seeds):** Overall-590 **`+9.32 pp [+6.84, +11.81]`** strict (`p_holm < 0.0018`) / **`+3.84 pp [+1.30, +6.38]`** relaxed (`p_holm = 0.0130`); `MATH-500` **`+11.73 pp`** strict / **`+6.67 pp`** relaxed (`p_holm < 0.0018`); `AIME 2024–2026` combined relaxed **`-11.85 pp [-17.78, -6.30]`** (`p_holm < 0.0018`, `40.00%` vs `30.74%` truncation). Gains concentrate in `MATH-500` and selected capabilities rather than universal reasoning superiority, and end-to-end improvement remains multifactorial.
- **Matched Post-Training Attribution (`Trained W4-4` vs post-hoc `Untrained Stock W4-4` at fixed nominal W4 decoder + INT4 PLE; separate post-hoc `m=12` Holm families, `paired_prompt_bootstrap_two_sided_empirical_with_plus_one`, `B=10,000`, `seed=0`, prompt-clustered across 3 decoding seeds `[0,1,2]`):**
  - *Overall-590 (`n=590`):* `52.15% → 71.13%` strict, `67.74% → 73.45%` relaxed. Three-seed prompt-clustered paired (`m=12`): **`+18.983 pp [+16.441, +21.638]`** strict / **`+5.706 pp [+3.785, +7.684]`** relaxed (`tail_count=0`, `p_two_sided_plus_one=0.0002`, `p_holm_plus_one=0.0024` / `< 0.0024` both). Seed-0 matched paired (`m=12`): **`+19.322 pp [+15.593, +23.220]`** strict / **`+6.780 pp [+3.729, +10.000]`** relaxed (`p_holm_plus_one=0.0024` both).
  - *MATH-500 (`n=500`):* `57.27% → 79.00%` strict, `74.73% → 81.40%` relaxed. Three-seed prompt-clustered paired (`m=12`): **`+21.733 pp [+18.867, +24.667]`** strict / **`+6.667 pp [+4.600, +8.733]`** relaxed (`tail_count=0`, `p_two_sided_plus_one=0.0002`, `p_holm_plus_one=0.0024` / `< 0.0024` both). Seed-0 matched paired (`m=12`): **`+20.80 pp [+16.60, +25.00]`** strict / **`+7.20 pp [+3.80, +10.60]`** relaxed (`p_holm_plus_one=0.0024` both).
  - *AIME 2024–2026 (`n=90`, non-significant):* `23.70% → 27.41%` strict (`+3.704 pp [-1.111, +8.519]`, `p_two_sided_plus_one=0.10359`, `p_holm_plus_one=0.20718`, n.s.); `28.89% → 29.26%` relaxed (`+0.370 pp [-4.444, +5.185]`, `p_two_sided_plus_one=0.87271`, `p_holm_plus_one=1.0`, n.s.).
  - *Interpretation:* Reflects the post-training recipe at fixed nominal precision (not isolated recipe components); strict-minus-relaxed is descriptive accounting only; single training seed × three decoding seeds.
- **AIME 3-Seed Relaxed Progression:** `Stock BF16 38.89%` → `Untrained Stock W4-4 28.89%` → `Trained W4-4 29.26%` → `H3-QAT-4 27.04%`. Most observed AIME degradation appears descriptively at untrained compression and is not substantially recovered by subsequent training (individual compression factors are not isolated).
- **Strongest Internal Control (`Trained W4-4`):** Approximately `0.18–0.19 GB` larger than `H3-QAT-4` (`~6.095` vs `~5.914 GB`), numerically matches or exceeds `H3-QAT-4` on sealed math accuracy (`71.13%` vs `70.45%` strict; `73.45%` vs `72.15%` relaxed), is a simpler strong alternative operating point, and has slightly higher measured GPU-seconds per strict-correct (`0.9237` vs `0.8589 s`). `H3-QAT-4` is the smallest measured internal deployment checkpoint among the final compared configurations and the stronger observed efficiency operating point (not claimed globally smallest, universally better, or statistically equivalent to `Trained W4-4`).
- **Separately Labeled Anonymous Public `math590_public` Seed-0 Live Validation (`6b1f1f4d`, `repro-check@1b22d553`, `1x RTX PRO 6000`, `18.00 min`, zero credentials, `logs/supplemental_p3_anon_repro_math590_s0.json`):** Reproduces both the MATH-500 gain and the AIME regression in one clean-clone job — `Overall-590` `H3-QAT-4` `420/590 (71.19%)` strict / `430/590 (72.88%)` relaxed vs `Stock BF16` `375/590 (63.56%)` / `418/590 (70.85%)` (paired strict `+7.63 pp [+3.73, +11.53]`, `p=0.00017`; paired relaxed `+2.03 pp [-1.69, +5.76]`, `p=0.331`, n.s.); `MATH-500` `79.60%/81.60%` vs `69.40%/76.20%` (`+10.20 / +5.40 pp`); `AIME 2024–2026` `24.44%/24.44%` vs `31.11%/41.11%` (paired relaxed `-16.67 pp [-26.67, -6.67]`, `p=0.0026`). Prior Attempt 2 `MATH-500`-only validation (`6b1de1ee`, `14.97 min`, `logs/phase2_anon_repro_attempt2_report.json`): `78.00%/80.00%` vs `69.80%/76.20%` (`+8.20 pp [+4.20, +12.20]` strict; `+3.80 pp [0.00, +7.60]` relaxed). Kept strictly separate from the historical 3-seed sealed table above.
- **Exploratory Stage-1 Continuous Master Control (`6b1f1f4a`, `logs/supplemental_p2_conv_w4_bf16_master_math500_s0.json`):** Evaluating the `conv_w4_23` continuous BF16 master without deployment packing on MATH-500 seed 0 yields `408/500 (81.60%)` strict / `415/500 (83.00%)` relaxed (vs archived Trained W4-4 seed 0 `79.40%/82.00%`), showing the MATH-500 shift precedes deployment packing; because the master trained with STE fake quantization, this does not isolate QAT from conventional BF16 SFT.

### B. Holdout Retention & Paired `Trained W4-8` MMLU-Pro-700 Comparison
- **S2 `MMLU-Pro-700` (14 balanced disciplines, `K=1`):** `H3-QAT-4` **`432/700 = 61.71%`** vs `Stock BF16` `68.29%` (`-6.58 pp`) and `Google W4 QAT` `65.43%` (`-3.72 pp`). Against **`Trained W4-8`** (`~7.504 GB` serialized, `428/700 = 61.14%`), `W4-8 minus H3 = -0.57 pp`, `10,000`-resample paired bootstrap 95% CI **`[-3.86, +2.71] pp`**, exact McNemar **`p = 0.797102`** (`logs/s2_paired_k1_trained_w4_8_vs_h3_qat_4_sanitized.json`). `Trained W4-8` did not demonstrate superiority over `H3-QAT-4` and did not recover the MMLU-Pro deficit; this does **NOT** establish equivalence, non-inferiority, or absence of an effect, and does **NOT** rule out W3 decoder layers, INT4 PLE, rounding, post-training, or interactions.
- **S5a Official IFEval (`327`) & BFCL v3 Single-Turn (`300`):** Standalone IFEval `79.51%` (`Fast Core` `87.46%`, `+26/-0`); BFCL single-turn `270/300 = 90.00%` vs `Stock BF16` `252/300 = 84.00%` (`+6.00 pp [+2.33, +9.67]`, McNemar `p=0.0021`) and `Google W4 QAT` `257/300 = 85.67%` (`+4.33 pp [+1.00, +8.00]`, `p=0.0241`; `logs/supplemental_s5a_bfcl_owner_paired_sanitized.json`). Conditional on thinking-mode compliance, all three checkpoints score `~90%` (`90.32%` BF16, `90.00%` H3, `89.86%` Google W4) and one structural retry lifts BF16 to `271/300 = 90.33%`, suggesting response-protocol compliance accounts for the observed standalone aggregate advantage (multi-turn/agentic capability not claimed).
- **S4 Isolated Advanced Math (`200` items):** Standalone `29.50%` strict / `30.50%` relaxed (`K=5` `36.50%` / `37.00%`, frozen `+6.50 pp`, `p_holm=0.006`; Stock BF16 higher ceiling `39.00% → 44.50%` relaxed; zero-`eval` safe-numeric TheoremQA point-estimate addendum adds `+1.50 pp` uniformly across all 3 models without recomputed CIs/p-values).

---

## 7. Key Limitations (Prominent Disclosure)

1. **AIME regression:** Sealed `AIME 2024–2026` relaxed accuracy drops `-11.85 pp` vs `Stock BF16` (`27.04%` vs `38.89%`, `p_holm < 0.0018`, `40.00%` vs `30.74%` truncation); most degradation appears descriptively at untrained compression (`28.89%`) without substantial post-training recovery.
2. **MMLU-Pro regression:** Standalone `S2 MMLU-Pro-700` trails `Stock BF16` by `-6.58 pp` (`61.71%` vs `68.29%`) and `Google W4 QAT` by `-3.72 pp` (`65.43%`).
3. **Single training seed:** All results use **one training seed** and **three decoding seeds** (`0, 1, 2`), bounding decoding variance only.
4. **Strong `Trained W4-4` alternative:** `Trained W4-4` (`~0.18–0.19 GB` larger) numerically matches or exceeds `H3-QAT-4` on sealed math accuracy and is a simpler strong alternative operating point.
5. **Answer-extraction and response-protocol dominance (CRITICAL):** Neither strict nor frozen relaxed grading is format-independent (frozen relaxed parses only post-`<channel|>` text). Completion-level Shapley decomposition (`logs/supplemental_completion_level_analysis.json`) shows `+9.07 pp` (`+136%`) of H3's MATH-500 relaxed gain over BF16 and `81.1%` (`+5.41 pp [+3.86, +6.99]`) of Trained W4-4's matched gain over Untrained W4-4 (`+1.26 pp [-0.47, +3.03]` conditional, n.s.) are associated with extractability. In an owner-side format-tolerant sensitivity audit of normally terminated no-thought-channel responses containing a single unambiguous raw `\boxed{}` answer credited on top of frozen relaxed grading (`logs/supplemental_owner_raw_boxed_sensitivity_sanitized.json`), `142/158` BF16 MATH-500 answers were mathematically correct (lifting BF16 from `73.60%` relaxed to `83.07%` MATH-500 and from `68.31%` relaxed to `76.44%` Overall-590 vs H3 `80.27%` → `80.60%` MATH-500 and `72.15%` → `72.43%` Overall-590, `H3 − BF16 = -4.01 pp [-6.05, -1.98]` Overall-590), while the matched-precision `Trained W4-4 − Untrained W4-4` gain persisted at `+3.07 pp [+1.27, +4.87]` MATH-500 (`p_holm18=0.0048`) and `+2.54 pp [+0.85, +4.24]` Overall-590 (`p_holm18=0.0280`).
6. **Historical held-out template-similarity flag:** Public `MATH-500` 5-level audit (`docs/release_drafts/MATH500_CONTAMINATION_AUDIT.md`) shows `0/4,612` flags in training and `0/172` in calibration, with `1/137` near-duplicate flag (`train_math/35022/s0`) exclusively in the held-out test split (owner-adjudicated `template_similarity`, `0` genuine duplicates, `0` gradient/calibration exposure); a separate `dev_math` `template_similarity` flag (`sft20a/train_math_v4/38597/g1`) was exposed during training. Automated checks do not rule out upstream pretraining overlap.
7. **Limited verifier generalization:** Supporting deterministic verification (`V3-A`) was validated via replay on targeted synthetic families (`120` items) and does not establish broad-domain verification generalization; historical `Final-300` deployment gates remain preserved at `recommended_for_deployment: false`.
8. **No broad GGUF/mobile comparison:** Physical RTX 5070 testing is strictly a native Halo/vLLM comparison (`GGUF`, `llama.cpp`, `Ollama`, `MLX`, and mobile quantization ecosystems outside scope; RTX 5060 stretch closed).
9. **No formal equivalence or non-inferiority conclusion:** Neither `H3-QAT-4` vs `Trained W4-4` (`p_holm = 1.00`) nor `Trained W4-8` vs `H3-QAT-4` (`p = 0.797102`) establishes statistical equivalence, non-inferiority, or absence of an effect.
10. **Historical provenance scope & separate experiment labeling:** Owner-side full `math590` equivalence verification (`logs/owner_public_vs_archived_equivalence_math590_sanitized.json`) established `protocol_equivalence_established: true` across all 4 dataset checksums, `590/590` ordered IDs/questions/reconstructed prompts, `1,770/1,770` seed mappings, and `0/8,850` per-item vLLM `prompt_tokens` mismatches; however, (a) post-hoc blind-only `stock_w4_4` omits `serving_image`, `frozen_decoding`, and `model_safetensors_sha256` from its archived summary (repack hashes logged separately), (b) historical `completions.jsonl` recorded per-item vLLM `prompt_tokens` rather than raw rendered-prompt hashes (rendered-prompt SHA-256 parity `397f0d72...` is established by deterministic reconstruction from verified identical files and pinned `chat_template.jinja`), and (c) historical 3-seed sealed results and the anonymous public `MATH-500` seed-0 validation remain separately labeled experiments.

---

## 8. Secondary Supporting Contribution: Adaptive CLI & Deterministic Verification

Kept strictly separate from standalone `H3-QAT-4` checkpoint claims, EdgeThink includes a companion own-model adaptive controller (`EdgeThink Core`) and allowlisted 9-tool pure-stdlib `BasetenSandbox` verifier (`EdgeThink Verified`, zero arbitrary model code, zero test-time cloud LLM calls; `scripts/edgethink/adaptive_infer_cli.py`):

- **Corrected Live Thinking-Enabled CLI Regression (`logs/live_cli_regression_report_rtxpro6000.json`):** **`18/18` cases passed** (`3` non-benchmark prompts × `6` `Fast|Balanced|Deep × V2|V3-A` configurations, `0` software integration failures, `0` model reasoning errors) on **HF Jobs NVIDIA RTX PRO 6000** (`6b1c62c2cc12545d6562c87b`, `$0.3460` run / `$0.3506` total) — **NOT re-executed on physical RTX 5070**. Do **not** infer broad domain reliability from three unique prompts.
- **Preserved Historical Caveats:**
  - The original failed physical RTX 5070 CLI smoke (`adaptive_cli_smoke_bundle.tar.gz`, SHA `19bc326a...`, `6/6` `rc=0` but semantic failure from a prior `tokenizer=None` defect) is preserved verbatim.
  - On the HF Jobs `18/18` run, all 18 primary cases, the `--no-thinking` check, clean server shutdown, and report publication completed cleanly in `448.99 s`, after which a trailing non-essential archive-copy step raised `NameError` on line 311 (`stage=ERROR`, `retry=0`, zero lost evidence).
  - Thinking-disabled (`--no-thinking`) generation worked on the tested prompt (`$$\boxed{699}$$`, canonical `has_think_marker=False`), while structured answer extraction (`extract_candidate_key`) remained unsupported (`chosen_key=None`) on `math`/`stem` domains without thinking-channel markers.

---

## 9. Anonymous Public Reproduction Command (`math590_public --seeds 0,1,2`)

Primary submitted evaluation protocol (`--suite math590_public --seeds 0,1,2`; pass `--suite math500_public --seed 0` for the verified `14.97 min` paired check, or `--model <repo>` for single-model 3-seed evaluation in `~18–20 min`). Run from a clean checkout inside unmodified `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on `1x RTX 6000 PRO` with all tokens unset and empty `HF_HOME`:

```bash
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HUB_TOKEN -u BASETEN_API_KEY \
  HF_HOME=/tmp/empty_hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  python3 -u scripts/edgethink/reproduce_eval.py \
  --suite math590_public --seeds 0,1,2 \
  --base-model google/gemma-4-E4B-it --base-revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c \
  --trained-model johannn05/edgethink-gemma4-e4b-h3-qat-4 --trained-revision eaad65b60fe31dfd12a1c01374808e6a6cc85571 \
  --concurrency 64 --anonymous --out-dir /tmp/edgethink_eval_out --report_to=none
```

Four-stage retraining & packing pipeline from pinned public dataset `johannn05/edgethink-gemma4-e4b-datasets@b2af0a98947e03bc8df7c3d016f6dd23163c15e7` (zero private-artifact dependencies; supports HF Jobs `HF_BUCKET` mode or zero-bucket single-node `MODE=local`; CPU-preflight verified from isolated clean checkout, independent end-to-end GPU retraining unexecuted):

```bash
HF_BUCKET="your-hf-user/your-private-bucket" bash scripts/edgethink/retrain_h3.sh
# Or single-node local sandbox without an HF Bucket:
MODE=local LOCAL_OUT_DIR=/tmp/edgethink_retrain_local bash scripts/edgethink/retrain_h3.sh
```

---

## 10. Licensing & Attribution

- **Model License:** Retains the base model's license: **Apache-2.0**, derived from `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` (`https://ai.google.dev/gemma/docs/gemma_4_license`). Trained with Halo (`https://github.com/whitecircle/halo`). Accompanying EdgeThink scripts/configs/evals are licensed under Apache-2.0 subject to applicable third-party rights (see `NOTICE`); unmodified Halo 1.3.0 remains under the Halo License.
- **Training Dataset:** Companion dataset `johannn05/edgethink-gemma4-e4b-datasets` (`4,612` train + `137` held-out test + `172` calibration; zero Baseten outputs in training targets; `795` NuminaMath human solutions quarantined and excluded). Offline behavioral audit/screening used Baseten Model APIs (`deepseek-ai/DeepSeek-V4.1-Flash` 672 calls, `deepseek-ai/DeepSeek-V4-Pro-0813` 50 calls; zero training targets, zero test-time cloud calls).
