# EdgeThink Priority 4 — Physical Consumer GPU Deployment Runbook (RTX 5070 12 GB + Optional RTX 5060 8 GB Stretch)

> **Execution & Scope Lock Status:** **PHYSICAL RTX 5070 DEPLOYMENT COMPLETE** (Vast.ai contract `65331205`, Offer `64429065`, Nevada US, `24.74` min total, **\$0.1557** actual settled spend, Auto-Billing OFF, independently verified `0` active instances and `0` volumes; canonical record in `logs/rtx5070_physical_deployment_report.json`). The original RTX 5070 live CLI smoke (`adaptive_cli_smoke_bundle.tar.gz`, SHA `19bc326a...`) is preserved verbatim as a semantic failure caused by the prior `tokenizer=None` defect; the corrected 6-mode `adaptive_infer_cli.py` passed **`18/18`** live cases on **HF Jobs `NVIDIA RTX PRO 6000`** (`6b1c62c2cc12545d6562c87b`, `$0.3460` run / `$0.3506` tot, `logs/live_cli_regression_report_rtxpro6000.json` — NOT re-executed on physical RTX 5070). **RTX 5060 8 GB stretch and GGUF benchmarking are permanently CLOSED.**  
> **Immutability:** `H3-QAT-4` (`83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`) remains permanently frozen. All frozen evaluations, protected Halo files, and `final_review: false` remain untouched.

---

## 1. Exact Pinned Container Runtime, CUDA Versions & Minimum Compatible Host Driver

Verified directly against the live Amazon ECR Public OCI manifest for `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (`sha256:1e15df4b1d0296e0e7076f5edd7a77a1e95c98a348ffedd92e4d43da25feebab`, `amd64/linux`, **`9.48 GB`** compressed layers) and Halo's `Dockerfile.vllm`:

| Container / Host Requirement | Exact Verified Value | Operational Implication |
|---|---|---|
| **Pinned Docker Image** | `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` | Unmodified Halo competition serving image (`vLLM 0.32.0`, commit `5df63a72...`). |
| **Container CUDA Runtime** | `CUDA_VERSION=13.0.2`, `NV_CUDA_CUDART_VERSION=13.0.96-1` | CUDA 13.0 major family (`torch ~2.13.0+cu130`). |
| **CUDA Forward Compat Flag** | **`VLLM_ENABLE_CUDA_COMPATIBILITY=0`** | **CRITICAL:** Forward compatibility is OFF, and consumer GeForce RTX 50-series GPUs do not use datacenter Tesla forward-compat packages. Host driver MUST natively support CUDA 13.0+. |
| **Minimum Host Linux Driver** | **NVIDIA Linux Driver `>= 580` (`R580+`, `cuda_max_good >= 13.0`)** | Recommended **`>= 595` (`R595/R615`, `cuda_max_good >= 13.2`)** per NVIDIA CUDA 13.x compatibility matrix. Reject any rental host `< 580`. |
| **Compiled CUDA Arch List** | `TORCH_CUDA_ARCH_LIST=7.5 8.0 8.6 8.9 9.0 10.0 12.0` | SM120 (`12.0`) is compiled into the container; FlashInfer autotune cache ran on `120f` on RTX PRO 6000. |
| **SM120 Consumer Honesty Guard** | RTX PRO 6000 Blackwell, RTX 5070, and RTX 5060 share SM120 (`12.0`); upstream Humming supports SM120. | **Do NOT assume compatibility with our exact pinned container** until verified live on physical RTX 5070 hardware (physical 12,227 MiB VRAM ceiling, PCIe/driver overhead, Humming kernel dispatch, and greedy numerical parity must all be empirically observed). |
| **Container Entrypoint & Security** | `ENTRYPOINT ["vllm", "serve"]`, `ENV VLLM_SERVER_DEV_MODE=1` | Launch rental container in SSH/bash mode (`--entrypoint ""` or Vast.ai SSH template) and run `consumer_gpu_smoke.py` in offline in-process `vllm.LLM` mode with **`VLLM_SERVER_DEV_MODE=0`** so zero HTTP/dev endpoints are ever exposed on an untrusted host. |
| **Host Disk / RAM / Bandwidth** | Disk `>= 60 GB` (recommend `80 GB`), System RAM `>= 28 GB` (recommend `32 GB`), Download `>= 500 Mbps` (recommend `>= 900 Mbps`) | Holds `~22 GB` unpacked image + largest single arm (`16.0 GB` BF16; `--cleanup-model-after-arm` deletes each arm's weights before downloading the next!). |

---

## 2. Competition Provider Eligibility Verification

Verified verbatim against `https://whitecircle.com/halo/competition/terms.md` (updated Nov 26, 2026), `https://whitecircle.com/halo/competition.md`, `AGENTS.md`, and `competition/submission.yaml`:

- **Verdict: ELIGIBLE as self-funded auxiliary physical-hardware verification**, subject to five mandatory compliance rules:
  1. **Use of own / third-party hardware permitted (`competition.md` Q&A):** *"Do I need my own GPUs? No. You can use your own if you have them, but the partners provide compute and API credits to every accepted participant."*
  2. **Sanctions compliance (`terms.md` §1.2):** Filter Vast.ai strictly to **verified hosts in non-sanctioned US/CA/EU jurisdictions** (never Russia, Belarus, or US-sanctioned regions).
  3. **Track & judge-hardware compliance (`competition/submission.yaml:60`, `terms.md` §4.2, §7.1):** `H3-QAT-4` was trained 100% on unmodified Halo 1.3.0; `competition/submission.yaml` keeps `run.hardware: "RTX 6000 PRO"` (one of the 5 judge-reproducible GPU types) for primary `ft-gemma` reproduction. Physical RTX 5070 / RTX 5060 measurements are supplementary physical-hardware verification evidence.
  4. **Partner-track separation (`AGENTS.md` Best-use tracks):** Do **NOT** add Vast.ai to `partner_tracks` (keep strictly `["modal", "baseten"]`). Disclose Vast.ai transparently in the writeup / model card as self-funded auxiliary verification (`<= $2.00` actual spend, separate from partner grants).
  5. **Zero-trust host hygiene (`terms.md` §5.1(b), `AGENTS.md`):** Transfer **ONLY** two sanitized files: `scripts/edgethink/consumer_gpu_smoke.py` and `configs/edgethink/h3_qat_4_sm120_sm100_parity_reference.json` (`15.7 KB`, 8 non-sealed public Frozen-710 dev prompts with zero gold answers). Place **ZERO** private credentials (`HF_TOKEN`, `BASETEN_API_KEY`, `.env`, SSH agent forwarding), **ZERO** private training artifacts, **ZERO** trajectories, and **ZERO** sealed evaluation data (`MATH-500`, `AIME`, `Final-300`, `reference/`, `*_owner*`) on the rental host. `consumer_gpu_smoke.py` enforces this at runtime by refusing to run if any forbidden secret env var is set and forcing `token=False` on every Hugging Face Hub download.

---

## 3. Live Physical Instance Availability Snapshot & Fresh Search Command

Read-only snapshot queried from Vast.ai's public catalog (`https://console.vast.ai/api/v0/bundles/`, zero auth, zero spend) on **2026-12-11** (`verified=True`, `num_gpus=1`, `cuda_max_good>=13.0`, `disk>=50 GB`, `cpu_ram>=24 GB`, `inet_down>=200 Mbps`, on-demand):

### Primary Target: Physical NVIDIA RTX 5070 (`12,227 MiB` VRAM, SM120) — All-In Billing Verified (2026-12-11 ~12:18 EST)

| Vast Offer ID (Live Snapshot) | Location | Driver (`cuda_max_good`) | RAM / Disk | Down (Mbps) | Compute (`$/hr`) | Storage (`$/GB/mo`) | Download (`$/GB`) | Est. 1-Hr All-In (`80 GB` disk + `45 GB` DL) | Reliability |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| `65088460` *(Lowest all-in)* | United Kingdom, GB | `610.57.04` (`13.3`) | `62.8 GB` / `334.5 GB` | `991` | `$0.1676` | `$0.080` | `$0.00130` | **`$0.235`** | `99.65%` |
| `63802019` *(Fast NA)* | British Columbia, CA | `620.73.04` (`13.5`) | `31.4 GB` / `858.1 GB` | `858` | `$0.1409` | `$0.080` | `$0.00260` | **`$0.267`** | `96.99%` |
| `51996961` *(Fastest DL)* | Connecticut, US | `595.91.07` (`13.2`) | `27.5 GB` / `135.2 GB` | `3,179` | `$0.1622` | `$0.200` | `$0.00260` | **`$0.302`** | `98.65%` |
| `62425073` *(US backup)* | Texas, US | `615.71.09` (`13.4`) | `31.4 GB` / `627.5 GB` | `906` | `$0.1378` | `$0.400` | `$0.00391` | **`$0.358`** | `99.22%` |

### Conditional Stretch Target: Physical NVIDIA RTX 5060 (`8,151 MiB` VRAM, SM120 — ONLY after RTX 5070 passes, separate owner approval, MUST begin before Friday 8:00 PM EST, `<= 45 min` cap)

| Vast Offer ID (Live Snapshot) | Location | Driver (`cuda_max_good`) | RAM / Disk | Down (Mbps) | Compute (`$/hr`) | Storage (`$/GB/mo`) | Download (`$/GB`) | Est. 45-Min All-In (`60 GB` disk + `20 GB` DL) | Reliability |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| `58427744` *(Recommended stretch)* | Latvia, LV (EU) | `595.71.05` (`13.2`) | `31.4 GB` / `355.0 GB` | `900` | `$0.1081` | `$0.133` | `$0.00260` | **`$0.145`** | `99.77%` |

*(Offers are live marketplace inventory; always run the fresh zero-spend query below immediately before renting.)*

---

## 4. Budget Proposal, Prepaid Deposit Authorization & 60-Minute Timebox

- **Proposed Maximum Actual Infrastructure Expenditure:** **`<= $2.00`** total actual compute + storage + transfer cost.
- **Projected Actual Spend:**
  - RTX 5070 12 GB (`<= 60 min` @ `~$0.14–$0.17/hr` + `80 GB` disk): **`~$0.16–$0.22`** actual spend.
  - Conditional RTX 5060 8 GB stretch (ONLY after RTX 5070 passes + separate owner approval + before Fri 8:00 PM EST; one attempt `<= 45 min` @ `~$0.108/hr` + `60 GB` disk + `20 GB` DL): **`~$0.14–$0.16`** all-in spend.
  - **Combined Projected Actual Spend:** **`~$0.38–$0.52`** (`~4×` safety margin below `$2.00` all-in cap).
- **SEPARATE OWNER AUTHORIZATION REQUIRED (Prepaid Deposit):**
  - Vast.ai requires a **`$5.00` minimum prepaid credit deposit** (`https://vast.ai/docs/billing`). This deposit exceeds the `$2.00` actual-spend proposal and **requires explicit separate owner authorization**.
  - **MANDATORY BEFORE ADDING CREDITS:** In Vast.ai **Account → Billing**, explicitly **DISABLE Automatic Billing / Auto-Pay** (no automatic top-ups).
  - **MANDATORY TEARDOWN RULE:** Stopping a Vast.ai instance pauses GPU billing **but continues charging storage**. You MUST run **`vastai destroy instance <INSTANCE_ID>`** (or **Destroy / Delete** in Web UI) immediately after downloading `export_bundle.tar.gz`!
- **Hard Execution Timebox:** **Maximum `60` minutes total wall clock** (from instance creation to final instance destruction). `consumer_gpu_smoke.py` enforces `--max-wall-minutes 42` on RTX 5070 so Docker image pull + model downloads + `scp` export + guaranteed `destroy` always finish comfortably inside 60 minutes.

### 4.1 Explicit 60-Minute Wall-Clock & Download Budget (Accounting for Docker + All 3 Models)

Total data transferred to the RTX 5070 host: Docker image **`9.48 GB`** compressed (`~22 GB` unpacked) + `H3-QAT-4` **`5.91 GB`** + `Google W4 QAT` **`11.51 GB`** + `Stock BF16` **`15.99 GB`** = **`42.89 GB` total** (`33.41 GB` model weights, deleted after each baseline arm so peak disk stays `< 45 GB`).

| Execution Stage (Strict Priority Order) | Data Downloaded | Est. Time @ `2,000 Mbps` (Offer `58930861`) | Est. Time @ `500 Mbps` (Conservative Floor) | Cumulative Wall Time (Fast / Conservative) |
|---|---:|---:|---:|---:|
| **1. Instance provision + Docker image pull & unpack + SSH + preflight** | `9.48 GB` | `~3.5 min` | `~6.0 min` | `3.5` / `6.0 min` |
| **2–5. H3-QAT-4 download+SHA + cold boot (`2048, c=1`) + kernels/0-offload + archived SM120/SM100 parity + 32-req reliability** | `5.91 GB` | `~4.5 min` | `~6.5 min` | `8.0` / `12.5 min` |
| **6a. Matched `google_w4_qat` download+SHA + `ctx2048_c1` (+ 1 MVC attempt if OOM) + delete weights** | `11.51 GB` | `~3.5 min` | `~6.5 min` | `11.5` / `19.0 min` |
| **6b. Matched `stock_bf16` download+SHA + `ctx2048_c1` (+ 1 MVC attempt if OOM) + delete weights** | `15.99 GB` | `~3.5 min` | `~7.5 min` | `15.0` / `26.5 min` |
| **7. H3-QAT-4 expansion (`ctx4096_c1` -> `ctx8192_c4`, reusing cached H3 weights) + cleanup** | `0.00 GB` | `~5.0 min` | `~6.0 min` | `20.0` / `32.5 min` |
| **Export `scp` + SHA verification + `vastai destroy instance` + safety margin** | `~0.01 GB` | `~2.0 min` | `~3.5 min` | **`22.0` / `36.0 min`** (`24–38 min` headroom inside 60m) |
| **8. Conditional RTX 5060 8 GB stretch (ONLY after RTX 5070 passes + separate owner approval + before Fri 8:00 PM EST; separate 1-attempt `<= 45 min` cap)** | `9.48 + 5.91 GB` | `~12–18 min` | `<= 45 min` | Separate `<= 45 min` stretch cap |

---

## 5. Audited 8-Step Priority Sequence & Genuine Archived Parity Reference (`consumer_gpu_smoke.py` v2)

The harness enforces the exact audited 8-step priority sequence so core H3-QAT-4 proof and matched baseline OOM/serving comparisons ALWAYS complete before optional larger-context expansion:

1. **Container & GPU startup (`preflight`):** Verify physical SM120 identity, host driver `>= 580` (CUDA `>= 13.0`), `CUDA_VERSION=13.0.2`, `vLLM 0.32.0`, RAM, disk, and zero leaked credential env vars.
2. **H3-QAT-4 cold boot at `2048` context, concurrency `1` (`ctx2048_c1_rel32`):** Download pinned `H3-QAT-4@eaad65b6...`, verify exact SHA-256 (`83f8829e...`), measure cold-start peak VRAM & steady-state VRAM with `cpu_offload_gb=0` and `swap_space=0`.
3. **Expected kernels & zero CPU weight offloading:** Inspect loaded vLLM modules via `LLM.apply_model` verifying `42` `HummingLinearKernel` + `126` `MarlinLinearKernel` + `CompressedTensorsEmbeddingWNA16Int` PLE + `cpu_param_count == 0` + `meta_param_count == 0`.
4. **Genuine Archived Reference Greedy Parity (NOT repeat-only consistency):** Runs the exact 8 **non-sealed** public Frozen-710 dev prompts from `configs/edgethink/h3_qat_4_sm120_sm100_parity_reference.json` (`15.7 KB`, max `392` prompt tokens, `gold_or_sealed_included: false`) using exact `packed_probe.py` tokenization (`tokenizer.encode(prompt, add_special_tokens=False)`) and `SamplingParams(temperature=0.0, max_tokens=16, logprobs=20, seed=0)`. Compares every token ID (`8×16 = 128` tokens) and chosen-token logprob directly against BOTH genuine archived references:
   - **RTX PRO 6000 (`sm_120`):** `artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int4/h3_qat_ple_int4.json`
   - **Modal B200 (`sm_100`):** `artifacts/b200_smoke_23/h3qat4_smoke1/h3_qat_ple_int4.json`
   - *(Pre-verified cross-GPU baseline: `8/8` prompts / `128/128` greedy tokens identical between RTX PRO 6000 and B200, max chosen-token logprob diff `0.045654`, zero non-finite logprobs. Repeat determinism on `DEMO_PROMPTS` is logged separately as `secondary_repeat_determinism`.)*
5. **32-request reliability (`reliability_requests=32`):** Executed immediately inside `h3_qat_4::ctx2048_c1_rel32` right after Steps 2–4 pass.
6. **Matched `google_w4_qat` and `stock_bf16` comparisons:** Executed at identical practical settings (`ctx2048_c1`: `max_model_len=2048, concurrency=1, max_num_batched_tokens=1024, gpu_memory_utilization=0.90, cpu_offload_gb=0, swap_space=0`), capturing genuine OOM logs verbatim and allowing up to **ONE** MVC attempt (`mvc_ctx1024_eager_c1`: `enforce_eager=True, max_model_len=1024, gpu_memory_utilization=0.95, cpu_offload_gb=0`). Each baseline's weights are deleted immediately after completion while H3 weights remain cached for Step 7.
7. **Larger context & concurrency on H3-QAT-4 (`ctx4096_c1`, then `ctx8192_c4`):** Executed ONLY after Steps 2–6 finish cleanly and only if remaining timebox allows.
8. **Conditional RTX 5060 8 GB stretch:** Separate run (`--profile rtx5060_stretch --arms h3_qat_4 --max-wall-minutes 35`) ONLY after successful RTX 5070 validation, sufficient remaining budget, and separate owner approval, and MUST begin before **Friday 8:00 PM EST** (one attempt, max `45` minutes total wall clock: text-only, eager execution, concurrency 1, `0.5 GiB` KV cache, `1024–2048` context, zero CPU offload).

All three models are verified public & non-gated on Hugging Face Hub (`token=False` enforced):

| Arm | Public HF Repo & Pinned Revision | `model.safetensors` Bytes | Exact Verified SHA-256 | Stage & Symmetric Startup Settings (`rtx5070`) | Failure / MVC Rule |
|---|---|---:|---|---|---|
| **`h3_qat_4`** | `johannn05/edgethink-gemma4-e4b-h3-qat-4@eaad65b60fe31dfd12a1c01374808e6a6cc85571` | `5,914,469,108` (`5.51 GiB`) | `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3` | **Stages 2–5:** `ctx2048_c1_rel32` (`limit_mm_per_prompt={"image":0,"video":0,"audio":0}`, `kv_cache_memory_bytes=2.5 GiB`, `expandable_segments:True`, `cudagraph=[1]`, `cpu_offload_gb=0`) → **Stage 7 (after baselines):** `ctx4096_c1` → `ctx8192_c4` (`3.0 GiB` KV) | Verifies `42` Humming + `126` Marlin + INT4 PLE + `cpu_param_count == 0` + `cpu_offload_gb=0`. Distinguishes `OOM_*` vs `KERNEL_OR_ARCH_ERROR` vs `INFRA_OR_DRIVER_ERROR`. |
| **`google_w4_qat`** | `google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa2357fb2bad8c51699a7558a4d1a965bb` | `11,513,861,828` (`10.72 GiB`) | `19d89d2a4b3e401a3eae75ec08ab112810421a036c91d8c8226b686be7fe0c5d` | **Stage 6a:** Exact symmetric `ctx2048_c1` (`limit_mm_per_prompt={0}`, `kv_cache_memory_bytes=2.5 GiB`, `expandable_segments:True`, `cpu_offload_gb=0`) | **Actually executed** (never predicted). Captures genuine OOM log verbatim + attempts **ONE** MVC (`mvc_ctx1024_eager_c1`, `0.5 GiB` KV, `enforce_eager=True`, `cpu_offload_gb=0`). |
| **`stock_bf16`** | `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` | `15,992,595,884` (`14.89 GiB`) | `cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503` | **Stage 6b:** Exact symmetric `ctx2048_c1` (`limit_mm_per_prompt={0}`, `kv_cache_memory_bytes=2.5 GiB`, `expandable_segments:True`, `cpu_offload_gb=0`) | **Actually executed** (never predicted). Captures genuine OOM log verbatim + attempts **ONE** MVC (`mvc_ctx1024_eager_c1`, `0.5 GiB` KV, `cpu_offload_gb=0`). |

---

## 6. Paste-Ready Execution Instructions (Owner-Operated After Deposit & Billing Authorization)

### Step 0 — Local Dry-Run & Live Offer Query (Windows PowerShell 5.1, `$0.00`)

```powershell
# 1. Confirm zero-spend dry-run plan locally:
python scripts/edgethink/consumer_gpu_smoke.py run --dry-run --work-dir "$env:TEMP\et_cgpu_work" --out-dir "$env:TEMP\et_cgpu_out" --allow-secret-env

# 2. Query fresh live verified RTX 5070 12 GB (US/CA/EU, cuda>=13.0, >=60GB disk, >=28GB RAM, >=500Mbps) — $0.00:
$body = @{
  gpu_name = @{ eq = "RTX 5070" }
  num_gpus = @{ eq = 1 }
  rentable = @{ eq = $true }
  verified = @{ eq = $true }
  cuda_max_good = @{ gte = 13.0 }
  disk_space = @{ gte = 80 }
  cpu_ram = @{ gte = 28000 }
  inet_down = @{ gte = 500 }
  order = @(,@("dph_total","asc"))
  limit = 10
  type = "on-demand"
} | ConvertTo-Json -Depth 5
(Invoke-RestMethod -Method Post -Uri "https://console.vast.ai/api/v0/bundles/" -ContentType "application/json" -Body $body).offers |
  Select-Object id, geolocation, gpu_name, gpu_ram, driver_version, cuda_max_good, dph_total, cpu_ram, disk_space, inet_down, reliability2 |
  Format-Table -AutoSize
```

### Step 1 — Rent Verified RTX 5070 Instance (Owner Action — ONLY After Disabling Auto-Billing & Authorizing `$5` Deposit)

Option A (Vast.ai Web Console — simplest, no local API key needed):
1. Verify **Account → Billing → Auto-Billing = OFF** and prepaid balance is funded (`$5.00` deposit authorized by owner).
2. Under **Templates**, create/select a custom Docker template with:
   - **Image Path:** `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`
   - **Launch Mode:** **Run interactive shell server, SSH** (overrides `ENTRYPOINT ["vllm", "serve"]` cleanly; do NOT expose extra public HTTP ports!)
   - **Disk Space:** **`80 GB`**
   - **Environment Variables:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `VLLM_SERVER_DEV_MODE=0` (**ZERO** `HF_TOKEN` or other secrets!)
3. Filter by **RTX 5070**, **1× GPU**, **Verified**, **CUDA >= 13.0 (Driver >= 580, prefer >= 595)**, **US/CA/EU**, **`<= $0.20/hr`**, click **Rent**, and copy the SSH host/port (`ssh -p <PORT> root@<HOST>` — **do NOT pass `-A` agent forwarding**!).

Option B (Vast.ai CLI, if `vastai` CLI is installed locally):
```powershell
# Replace <OFFER_ID> with a verified US/CA/EU RTX 5070 offer from Step 0:
vastai create instance <OFFER_ID> `
  --image public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 `
  --disk 80 --ssh --direct `
  --env "-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e VLLM_SERVER_DEV_MODE=0"
vastai show instances
```

### Step 2 — Upload ONLY the Two Sanitized Files (ZERO Repo Clone, ZERO Credentials!)

```powershell
# Replace <INSTANCE_ID>, <PORT>, and <HOST> with the Vast.ai instance details (NEVER use ssh -A!):
$INSTANCE_ID = <INSTANCE_ID>
$VAST_PORT = <PORT>
$VAST_HOST = "<HOST>"
$LOCAL_OUT = "..\edgethink_consumer_gpu_results\rtx5070"
New-Item -ItemType Directory -Force -Path $LOCAL_OUT | Out-Null

# Wrap upload -> remote execution -> export in try/finally so BOTH success and failure paths ALWAYS destroy the instance!
try {
  scp -o StrictHostKeyChecking=accept-new -P $VAST_PORT `
    scripts/edgethink/consumer_gpu_smoke.py `
    configs/edgethink/h3_qat_4_sm120_sm100_parity_reference.json `
    "root@${VAST_HOST}:/tmp/"

  # Step 3a — Preflight (Stage 1): verify SM120, driver >= 580, CUDA 13.0.2, clean env, disk >= 50 GiB
  ssh -o ForwardAgent=no -p $VAST_PORT "root@${VAST_HOST}" @"
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HUB_TOKEN -u BASETEN_API_KEY -u GITHUB_TOKEN \
  VLLM_SERVER_DEV_MODE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 -u /tmp/consumer_gpu_smoke.py preflight
"@
  if ($LASTEXITCODE -ne 0) { throw "Preflight failed (exit $LASTEXITCODE); aborting and destroying instance." }

  # Step 3b — Ordered Stages 2-7 (<= 42 min hard cutoff; try/finally inside Python ALWAYS builds export_bundle.tar.gz)
  ssh -o ForwardAgent=no -p $VAST_PORT "root@${VAST_HOST}" @"
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HUB_TOKEN -u BASETEN_API_KEY -u GITHUB_TOKEN \
  VLLM_SERVER_DEV_MODE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/tmp/edgethink_consumer_gpu_work/hf \
  python3 -u /tmp/consumer_gpu_smoke.py run \
    --profile rtx5070 \
    --arms h3_qat_4,google_w4_qat,stock_bf16 \
    --archived-parity-ref /tmp/h3_qat_4_sm120_sm100_parity_reference.json \
    --work-dir /tmp/edgethink_consumer_gpu_work \
    --out-dir /tmp/edgethink_consumer_gpu_out \
    --max-wall-minutes 42 \
    --cleanup-model-after-arm
"@
}
finally {
  # Step 4 — Export whatever artifacts were produced (works on BOTH success and partial-failure paths!)
  Write-Host "Attempting result export before mandatory destroy..."
  scp -o ConnectTimeout=15 -P $VAST_PORT `
    "root@${VAST_HOST}:/tmp/edgethink_consumer_gpu_out/export_bundle.tar.gz" `
    "$LOCAL_OUT\rtx5070_export_bundle.tar.gz"
  if ($LASTEXITCODE -ne 0) {
    # Fallback: salvage raw logs if bundle wasn't packed before SSH/OOM interrupt
    scp -o ConnectTimeout=15 -r -P $VAST_PORT `
      "root@${VAST_HOST}:/tmp/edgethink_consumer_gpu_out" `
      "$LOCAL_OUT\salvaged_raw"
  }

  # MANDATORY DESTROY ON BOTH SUCCESS AND FAILURE PATHS (Stop alone keeps billing storage!)
  Write-Host "Destroying Vast.ai instance $INSTANCE_ID ..."
  vastai destroy instance $INSTANCE_ID
  vastai show instances
}

# Verify downloaded bundle locally (after instance is already destroyed and billing is $0.00/hr):
if (Test-Path "$LOCAL_OUT\rtx5070_export_bundle.tar.gz") {
  Get-FileHash "$LOCAL_OUT\rtx5070_export_bundle.tar.gz" -Algorithm SHA256
  tar -xzf "$LOCAL_OUT\rtx5070_export_bundle.tar.gz" -C $LOCAL_OUT
  Get-Content "$LOCAL_OUT\consumer_gpu_smoke_export\summary.md"
}
```

### Emergency Cleanup Checklist (Failure, Timeout, SSH Drop, or Local Terminal Crash)

If the local PowerShell window closes or SSH hangs/drops before `finally` runs:
1. **CLI immediate destroy:** `vastai show instances` → `vastai destroy instance <INSTANCE_ID>` → re-run `vastai show instances` and confirm empty list (`0` instances).
2. **Web Console immediate destroy (if `vastai` CLI unavailable):** Open `https://cloud.vast.ai/instances/` → click **Destroy (trash icon)** (NOT Pause/Stop!) on `<INSTANCE_ID>` → refresh page to confirm `0` instances and check **Account → Billing** to confirm **Auto-Billing = OFF** and actual spend `<= $2.00`.
3. **Never leave a failed/OOM instance idle:** Even if `preflight` rejects a driver `< 580` or an unexpected error aborts Stage 2, destroy immediately (elapsed `< 5 min`, cost `< $0.02`).

### Step 4b — Optional Live Adaptive CLI Operational Smoke Test on RTX 5070 (Section 6, Non-Benchmark Prompts Only)

If `<= 10` minutes remain inside the 60-minute RTX 5070 cap after Step 3b succeeds (before `destroy`), start a temporary localhost-only `vllm serve` (never bound to `0.0.0.0`, `VLLM_SERVER_DEV_MODE=0`) against cached H3-QAT-4 weights and test `fast`/`balanced`/`deep` with `v2`/`v3a` on 2 non-benchmark prompts (`--sandbox local`), saving compact JSONs into `/tmp/edgethink_consumer_gpu_out/adaptive_cli_smoke_*.json` before export & destroy.

### Step 5 — Conditional Stretch: Physical RTX 5060 8 GB (ONLY After RTX 5070 Passes + Separate Owner Approval + Before Friday 8:00 PM EST, Max `45` Min, 1 Attempt)

Configuration enforced by `--profile rtx5060_stretch`: **text-only** (`limit_mm_per_prompt={"image":0,"video":0,"audio":0}`), **`enforce_eager=True`**, **`concurrency=1`**, **`0.5 GiB` (`536,870,912 B`) KV cache**, **`2048` context (`1024` MVC fallback)**, **zero CPU offload**. If unsuccessful, capture real failure + memory telemetry and close without iterative hacks.

```powershell
# Only proceed AFTER RTX 5070 passes, before Fri 8:00 PM EST, with separate owner approval & budget headroom.
# Rent verified EU/US/CA RTX 5060 8 GB (e.g. offer 58427744, driver >= 580, 60 GB disk, <= $0.12/hr) with same image & env.
$INSTANCE_ID_2 = <INSTANCE_ID_2>
$VAST5060_PORT = <PORT2>
$VAST5060_HOST = "<HOST2>"
$LOCAL_OUT_5060 = "..\edgethink_consumer_gpu_results\rtx5060"
New-Item -ItemType Directory -Force -Path $LOCAL_OUT_5060 | Out-Null

try {
  scp -o StrictHostKeyChecking=accept-new -P $VAST5060_PORT `
    scripts/edgethink/consumer_gpu_smoke.py `
    configs/edgethink/h3_qat_4_sm120_sm100_parity_reference.json `
    "root@${VAST5060_HOST}:/tmp/"

  ssh -o ForwardAgent=no -p $VAST5060_PORT "root@${VAST5060_HOST}" @"
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HUB_TOKEN -u BASETEN_API_KEY -u GITHUB_TOKEN \
  VLLM_SERVER_DEV_MODE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/tmp/edgethink_consumer_gpu_work/hf \
  python3 -u /tmp/consumer_gpu_smoke.py run \
    --profile rtx5060_stretch \
    --arms h3_qat_4 \
    --archived-parity-ref /tmp/h3_qat_4_sm120_sm100_parity_reference.json \
    --work-dir /tmp/edgethink_consumer_gpu_work \
    --out-dir /tmp/edgethink_consumer_gpu_out \
    --max-wall-minutes 35 \
    --cleanup-model-after-arm
"@
}
finally {
  scp -o ConnectTimeout=15 -P $VAST5060_PORT `
    "root@${VAST5060_HOST}:/tmp/edgethink_consumer_gpu_out/export_bundle.tar.gz" `
    "$LOCAL_OUT_5060\rtx5060_export_bundle.tar.gz"
  vastai destroy instance $INSTANCE_ID_2
  vastai show instances
}
```
