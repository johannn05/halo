# Public-Release, Sealed-Evaluation, Trajectory & Clean-Checkout Runbook

**Date:** 2026-12-09 (Post-Freeze, Repaired)  
**Frozen Standalone Flagship:** **`H3-QAT-4`** (`johannn05/edgethink-h3-qat-4-fallback`, `model.safetensors` SHA-256 `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`, `5,914,469,108` B serialized, `5.97 GiB` loaded, B200-verified, pinned Halo 1.3.0 / `base_commit e4048dd7cbbfbc71dacf58281fa0f9063675af9f`).  
**Full Inherited Weight Lineage (600 cumulative gradient steps + 1 PTQ calibration pass):**  
`Stock BF16 (google/gemma-4-E4B-it@4ecc2ba6)` → **Stage 1 W4 SFT (`conv_w4_23`)** (`350` steps on `shortest_natural_sft`, `configs/edgethink/controls/sft_stock_w4_23_shortest_natural.yaml`, master `acb4226fb2416cbc...`) → **Wave C PTQ Fixed-Affine Calibration (`H3-Affine-4`)** (`172` cal rows, `0` gradient steps, grid `3049efa31c09ab22...`) → **Stage 2 Wave D `H3-QAT-4`** (`250` steps on `shortest_natural_sft`, `configs/edgethink/controls/sft_h3_qat_23_shortest_natural.yaml`, master `c109dac12f1c4f58...`, packed `83f8829ee1717ec9...`, served decoder `441ddfb22139c50d...`).  
**Status:** **`final_review: false`**, **ZERO public uploads performed**, **ZERO `reference/` access**, pre-freeze weight training & checkpoint selection **PERMANENTLY CLOSED**.

---

## 1. Authoritative Halo Competition Rules for Private Trajectories (`> 10 MB`)

Verified directly against [`AGENTS.md`](../AGENTS.md) (lines 103–136) and the `competition/submission.yaml` template on the `halo` remote `competition` branch (lines 142–151):
- **Public HF upload is required for sanitized archives `> 10 MB`:** `AGENTS.md` and `competition/submission.yaml` state that files `> 10 MB` are dropped by the competition App and total changed files must stay `< 100 MB` (history included). Any sanitized trajectory archive `> 10 MB` MUST be uploaded to a **public** Hugging Face repository and listed as an `https://huggingface.co/...` URL in `trajectories:`.
- **Private HF repositories are unreadable by judges** (`AGENTS.md:136`). Never commit raw session logs to git and never upload unscanned trajectories anywhere.
- **Automated filtering + redaction + pinned Docker `trufflehog` read-only scan + mandatory owner manual review:** Secret scanning alone is insufficient (it does not catch unrelated projects, personal paths, PII, private bucket layouts, or sealed references). Always run `scripts/edgethink/prepare_trajectories.py`, inspect `inclusion_exclusion_manifest.json` and `redaction_summary.json`, run pinned Docker `trufflehog` with `:ro` read-only mount, manually spot-check the staged files, and publish ONLY after explicit owner approval.

---

## 2. Thursday Morning Mandatory Four-Model Sealed Evaluation (`MATH-500` + `AIME 2024–2026`)

> **Funding Pool:** Dedicated **`$16.00` HF final-validation reserve** (100% untouched; `$9.00` Modal final-val reserve untouched as contingency).  
> **Strict Isolation:** Owner executes directly inside isolated HF `rtx-pro-6000` jobs using `scripts/edgethink/sealed_eval_runner.py --sealed-ok`. Agents NEVER inspect `reference/` or execute sealed evaluation.  
> **Matched Frozen Decoding Settings:** Unmodified `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, native `/v1/completions` (`skip_special_tokens=False`, `add_special_tokens=False`, Gemma-4 `enable_thinking=True`), `temperature=1.0, top_p=0.95, top_k=64, max_tokens=6144, max_model_len=16384, max_num_batched_tokens=16384, dtype=bfloat16, --enable-prefix-caching`, **single `vllm serve` launch per arm**, `seeds=[0, 1, 2]` (`590 × 3 = 1,770` completions/arm; `7,080` across 4 arms), locked SymPy strict boxed (`evaluation/parsing.py`) + relaxed unboxed (`scripts/edgethink/unboxed_answer_audit.py`), full raw completion preservation (`completions.jsonl`), zero tools, zero cloud LLM calls.

### Verified Four-Model Arm Staging & `$16.00` HF Reserve Reconciliation

| Order & Arm | Exact Source, Revision / Bucket Staging & Hash Pin | Expected Min / USD | Conservative Min / USD | Hard Timeout / Cap USD |
|---|---|---:|---:|---:|
| **1. `h3_qat_4` (Frozen Flagship)** | `johannn05/edgethink-h3-qat-4-fallback` (`model.safetensors` `5,914,469,108` B, SHA `83f8829e...`, served `441ddfb2...`) | `37.6 m` / `$1.72` | `60.9 m` / `$2.79` | `75 m` / `$3.44` |
| **2. `stock_bf16`** | `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` (`15,882,477,500` B) | `56.7 m` / `$2.60` | `86.0 m` / `$3.94` | `95 m` / `$4.35` |
| **3. `google_w4_qat`** | `google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa2357fb2bad8c51699a7558a4d1a965bb` (`11,513,861,828` B) | `47.5 m` / `$2.18` | `73.0 m` / `$3.35` | `85 m` / `$3.90` |
| **4. `trained_w4_4` (`conv_w4_marlin_ple_int4`)** | **NO pre-packed HF repo.** Materialized on-the-fly (~48s) from bucket master `hf://buckets/johannn05/edgethink-runs/conv_w4_23/train/decoder_master.safetensors` (`acb4226f...`) overlaid on `stock_bf16@4ecc2ba6` + `deploy_bench_22f.py pack --config conv_w4_marlin_ple_int4` -> `6,095,091,300` B, SHA `370075de...`, served `ef0cd7f8...` | `40.0 m` / `$1.83` | `62.5 m` / `$2.86` | `75 m` / `$3.44` |
| **Total (All 4 Arms, 7,080 completions)** | **HF Final-Val Reserve: `$16.00`** (`rtx-pro-6000` @ `$2.75/hr`) | **`181.8 m` / `$8.33`** | **`282.4 m` / `$12.94`** | **`330 m` / `$15.13`** |

> **Reserve Reconciliation & Shortfall Flag:**
> - **Fits inside `$16.00` reserve:** Expected **`$8.33`** (`$7.67` headroom), conservative **`$12.94`** (`$3.06` headroom), hard timeout cap sum **`$15.13`** (`$0.87` cap headroom).
> - **Tight Retry-Margin Warning:** Because `$15.13` leaves only `$0.87` cap headroom (less than one failed-arm retry), **run sequentially in order 1 → 2 → 3 → 4**: complete the 3 primary arms (`h3_qat_4`, `stock_bf16`, `google_w4_qat`; 3-arm cap `$11.69`, expected `$6.50`), confirm settled remaining HF final-val reserve `>= $3.44`, then launch arm 4 (`trained_w4_4`). If any retry tightens the `$16.00` HF reserve, route `trained_w4_4` to the untouched `$9.00` Modal final-val reserve (where `edgethink-runs:/masters/conv_w4_23/decoder_master.safetensors` is already archived).

### Exact Executable Owner Commands (Zero Broken Flags)

First, verify the dry-run plan and archive the clean checkout to the private bucket (from repo root):

```powershell
# 0. Dry-run budget & command verification ($0.00, zero sealed reads):
python scripts/edgethink/sealed_eval_runner.py --arm all --dry-run

# 1. Stage clean checkout tarball into private bucket (zero reference/ files):
git archive --format=tar.gz -o "$env:TEMP\edgethink_checkout.tar.gz" HEAD
hf buckets cp "$env:TEMP\edgethink_checkout.tar.gz" hf://buckets/johannn05/edgethink-runs/sealed_eval_final_20261210/_inputs/edgethink_checkout.tar.gz
```

Then run each arm sequentially on HF `rtx-pro-6000` inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`:

```bash
# Arm 1: Frozen Flagship H3-QAT-4 (75m cap = $3.44; verifies 83f8829e... before serving)
hf jobs run --detach --flavor rtx-pro-6000 --timeout 75m \
  --volume hf://buckets/johannn05/edgethink-runs:/outputs \
  --env HF_HOME=/tmp/hf --secrets HF_TOKEN \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 \
  bash -lc "mkdir -p /tmp/edgethink && tar -xzf /outputs/sealed_eval_final_20261210/_inputs/edgethink_checkout.tar.gz -C /tmp/edgethink && cd /tmp/edgethink && PYTHONPATH=/tmp/edgethink:/workspace python3 -u scripts/edgethink/sealed_eval_runner.py --arm h3_qat_4 --sealed-ok --download-hub --seeds 0,1,2 --max-tokens 6144 --concurrency 32 --bucket-mount /outputs --out-dir /tmp/edgethink_sealed_eval/h3_qat_4 && cp -r /tmp/edgethink_sealed_eval/h3_qat_4 /outputs/sealed_eval_final_20261210/h3_qat_4"

# Arm 2: Stock BF16 (95m cap = $4.35; pinned rev 4ecc2ba6...)
hf jobs run --detach --flavor rtx-pro-6000 --timeout 95m \
  --volume hf://buckets/johannn05/edgethink-runs:/outputs \
  --env HF_HOME=/tmp/hf --secrets HF_TOKEN \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 \
  bash -lc "mkdir -p /tmp/edgethink && tar -xzf /outputs/sealed_eval_final_20261210/_inputs/edgethink_checkout.tar.gz -C /tmp/edgethink && cd /tmp/edgethink && PYTHONPATH=/tmp/edgethink:/workspace python3 -u scripts/edgethink/sealed_eval_runner.py --arm stock_bf16 --sealed-ok --download-hub --seeds 0,1,2 --max-tokens 6144 --concurrency 32 --bucket-mount /outputs --out-dir /tmp/edgethink_sealed_eval/stock_bf16 && cp -r /tmp/edgethink_sealed_eval/stock_bf16 /outputs/sealed_eval_final_20261210/stock_bf16"

# Arm 3: Google Official W4 QAT (85m cap = $3.90; pinned rev 6cd26aaa...)
hf jobs run --detach --flavor rtx-pro-6000 --timeout 85m \
  --volume hf://buckets/johannn05/edgethink-runs:/outputs \
  --env HF_HOME=/tmp/hf --secrets HF_TOKEN \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 \
  bash -lc "mkdir -p /tmp/edgethink && tar -xzf /outputs/sealed_eval_final_20261210/_inputs/edgethink_checkout.tar.gz -C /tmp/edgethink && cd /tmp/edgethink && PYTHONPATH=/tmp/edgethink:/workspace python3 -u scripts/edgethink/sealed_eval_runner.py --arm google_w4_qat --sealed-ok --download-hub --seeds 0,1,2 --max-tokens 6144 --concurrency 32 --bucket-mount /outputs --out-dir /tmp/edgethink_sealed_eval/google_w4_qat && cp -r /tmp/edgethink_sealed_eval/google_w4_qat /outputs/sealed_eval_final_20261210/google_w4_qat"

# Arm 4: Trained W4-4 (75m cap = $3.44; overlays bucket master acb4226f... -> repacks 370075de... -> verifies before serving)
hf jobs run --detach --flavor rtx-pro-6000 --timeout 75m \
  --volume hf://buckets/johannn05/edgethink-runs:/outputs \
  --env HF_HOME=/tmp/hf --secrets HF_TOKEN \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 \
  bash -lc "mkdir -p /tmp/edgethink && tar -xzf /outputs/sealed_eval_final_20261210/_inputs/edgethink_checkout.tar.gz -C /tmp/edgethink && cd /tmp/edgethink && PYTHONPATH=/tmp/edgethink:/workspace python3 -u scripts/edgethink/sealed_eval_runner.py --arm trained_w4_4 --sealed-ok --download-hub --seeds 0,1,2 --max-tokens 6144 --concurrency 32 --bucket-mount /outputs --out-dir /tmp/edgethink_sealed_eval/trained_w4_4 && cp -r /tmp/edgethink_sealed_eval/trained_w4_4 /outputs/sealed_eval_final_20261210/trained_w4_4"
```

*(Pinned sealed dataset revisions: `HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`, `HuggingFaceH4/aime_2024@2fe88a2f1091d5048c0f36abc874fb997b3dd99a`, `MathArena/aime_2025@c94da77eb22bbd6439e62a323bec18493a421302`, `MathArena/aime_2026@d61f486805306e6e6b5913504c07763a99e1b112`.)*

### Post-Completion 4-Arm Aggregation, Holm-Bonferroni CIs & Manifest Snippet

After downloading the completed arm directories from the private bucket outside the git tree (`..\edgethink_sealed_eval_final\{h3_qat_4,stock_bf16,google_w4_qat,trained_w4_4}`):

```powershell
hf buckets sync hf://buckets/johannn05/edgethink-runs/sealed_eval_final_20261210 "..\edgethink_sealed_eval_final"
python scripts/edgethink/sealed_eval_runner.py --aggregate-dir "..\edgethink_sealed_eval_final"
# Verifies completions.jsonl SHA-256 + digest_verification, computes paired prompt-clustered
# 10,000-resample bootstrap CIs with Holm-Bonferroni step-down correction, and writes:
#   ..\edgethink_sealed_eval_final\aggregated_4arm_report.json
#   ..\edgethink_sealed_eval_final\submission_result_snippet.yaml
```

---

## 3. Public Hugging Face Checkpoint, Dataset & Sanitized Trajectory Publication (Owner-Only, Post-Sealed Eval)

### (a) Public Checkpoint Upload (`johannn05/edgethink-gemma4-e4b-h3-qat-4`)

Uploads weights (`model.safetensors`), tokenizer (`tokenizer.json`, `tokenizer_config.json`), model & quantization metadata (`config.json` containing `quantization_config` for `compressed-tensors` Humming INT3 g=32 + Marlin INT4 g=64 + INT4 PLE), `generation_config.json`, `processor_config.json`, `chat_template.jinja`, `SHA256SUMS`, and finalized `README.md`:

```powershell
# 1. Stage verified private checkpoint snapshot locally OUTSIDE git repo
$STAGE = "..\edgethink_public_model_stage"
if (Test-Path $STAGE) { Remove-Item -Recurse -Force $STAGE }
hf download johannn05/edgethink-h3-qat-4-fallback --repo-type model --local-dir $STAGE

# 2. Verify required files and exact model.safetensors SHA-256 BEFORE any public upload
$REQUIRED = @(
  "model.safetensors", "config.json", "generation_config.json",
  "processor_config.json", "tokenizer.json", "tokenizer_config.json",
  "chat_template.jinja"
)
foreach ($f in $REQUIRED) {
  if (-not (Test-Path (Join-Path $STAGE $f))) { throw "Missing required checkpoint file: $f" }
}
$HASH = (Get-FileHash (Join-Path $STAGE "model.safetensors") -Algorithm SHA256).Hash.ToLower()
$SIZE = (Get-Item (Join-Path $STAGE "model.safetensors")).Length
if ($HASH -ne "83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3" -or $SIZE -ne 5914469108) {
  throw "Flagship checksum/size mismatch: $HASH ($SIZE bytes)"
}

# 3. Verify quantization_config is present in config.json, write SHA256SUMS, and copy finalized README.md
python -c "import json; c=json.load(open(r'$STAGE\config.json')); assert 'quantization_config' in c, 'missing quantization_config'; print('quantization_config OK:', c['quantization_config'].get('format'))"
Get-ChildItem $STAGE -File | Sort-Object Name | ForEach-Object {
  $h = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower()
  "$h  $($_.Name)"
} | Set-Content (Join-Path $STAGE "SHA256SUMS") -Encoding ascii
Copy-Item "docs\release_drafts\HF_MODEL_CARD_DRAFT.md" (Join-Path $STAGE "README.md") -Force

# 4. Create public HF model repo and upload verified directory, then capture exact public revision SHA
hf repo create johannn05/edgethink-gemma4-e4b-h3-qat-4 --repo-type model --exist-ok
hf upload johannn05/edgethink-gemma4-e4b-h3-qat-4 $STAGE . --repo-type model
hf repo info johannn05/edgethink-gemma4-e4b-h3-qat-4 --repo-type model
```

### (b) Public Dataset Upload & Source-Specific Redistribution Rights

| Subset / File | Upstream Source & License | Redistribution Handling |
|---|---|---|
| `shortest_natural_sft` non-math prompts (`Tulu-3` `951` ODC-By 1.0, `Hermes` `1,432` Apache-2.0, `UltraChat` `810` MIT) + Gemma-4 / student assistant traces | Permissive licenses (`ODC-By 1.0`, `Apache-2.0`, `MIT`) | Direct public HF upload permitted with required license notices in `README.md`. |
| `shortest_natural_sft` math prompts (`DeepScaleR-Preview-Dataset@b6ae8c60...`, `1,419` train) + `dev_math.jsonl` (`150`, SHA `a466f89a...`) | Upstream Hub card declares **MIT**, but contains mixed historical competition-problem statements | **Owner choice:** either direct public upload with MIT + third-party provenance notice, OR hash-verified reconstruction pointer (`manifests/dataset_splits_sha256.json` + `manifests/training_mix_sha256.json` + `scripts/edgethink/sft_efficiency_data.py` pinned to `b6ae8c60...`). Note: Competition Terms / `AGENTS.md` expect public HF datasets; confirm with organizers before omitting text. |
| `eval_80_tasks.jsonl` (`dac95ed9...`) & `Nemotron-Science-v1` STEM rows | `nvidia/Nemotron-Science-v1@8c656d05...` (**CC BY 4.0**) | Direct public upload permitted with required CC BY 4.0 attribution & modification statement. |
| `validation_160_v2.jsonl` (`38d92699...`: `80` OpenR1 math + `80` Nemotron STEM) | `open-r1/OpenR1-Math-220k@e4e141ec...` (Apache-2.0 compilation over `AI-MO/NuminaMath-1.5` problem statements) | Publish pointer + SHA-256 reconstruction manifest for OpenR1 math problem statements (or full file per owner rights decision); **`795` NuminaMath human solutions remain permanently quarantined & excluded**. |
| `artifacts/edgethink_eval/cal72_dev.jsonl` (programmatic Cal-72 suite) | 100% original programmatic generators (Apache-2.0) | Direct public upload permitted; **Final-300 gold answers stay owner-isolated until post-eval release**. |
| **Sealed benchmarks (`MATH-500`, `AIME 2024–2026`, `reference/`)** | Third-party sealed test sets | **NEVER upload to our dataset repo.** Referenced strictly by pinned upstream Hub revisions. |

```powershell
# 1. Build rights-aware public dataset staging directory OUTSIDE the git repo tree.
#    --mode pointer (RECOMMENDED default): directly includes permissive sources (Tulu-3 ODC-By,
#    Hermes Apache-2.0, UltraChat MIT, Nemotron-Science-v1 CC BY 4.0, original Cal-72 &
#    style_controlled_math_60, and locally generated assistant traces); replaces third-party
#    DeepScaleR & OpenR1/NuminaMath-1.5 prompts with hash-verified reconstruction pointers;
#    ALWAYS strips quarantined NuminaMath `reference_solution` text (even under --mode full!)
#    and blocks sealed `reference/` or Final-300 paths.
python scripts/edgethink/build_dataset_release_bundle.py --mode pointer --out-dir "..\edgethink_public_dataset_stage"

# 2. Owner review of RELEASE_MANIFEST.json & SHA256SUMS, then upload staged folder:
Get-Content "..\edgethink_public_dataset_stage\RELEASE_MANIFEST.json"
hf repo create johannn05/edgethink-gemma4-e4b-datasets --repo-type dataset --exist-ok
hf upload johannn05/edgethink-gemma4-e4b-datasets "..\edgethink_public_dataset_stage" . --repo-type dataset

# 3. Upload owner-reviewed, pinned-trufflehog-verified sanitized trajectories archive (>10 MB -> public HF URL):
hf upload johannn05/edgethink-gemma4-e4b-datasets "..\edgethink_trajectories_sanitized.tar.gz" trajectories/edgethink_trajectories_sanitized.tar.gz --repo-type dataset
```

---

## 4. Clean-Checkout Reproduction Resolution (Anonymous vs. Gated Upstream)

### Key Distinctions Resolved
1. **Submission Branch vs. `base_commit` (`e4048dd7...`):** `scripts/edgethink/reproduce_eval.py` does NOT exist at `base_commit` (`e4048dd7...`, unmodified Halo 1.3.0). On post-training tracks (`ft-gemma`), `finetune.eval_command` runs from a clean checkout of the submission branch (`johannn05/halo@<PUBLIC_COMMIT_SHA>`) scoring both the base model (`google/gemma-4-E4B-it@4ecc2ba6...`) and trained flagship (`johannn05/edgethink-gemma4-e4b-h3-qat-4@<PUBLIC_MODEL_REV>`) in identical conditions.
2. **Upstream Gemma Gating & License Status:**
   - **Path A — True Anonymous Reproduction (Observed Current Status):** `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` was observed on HF Hub as **non-gated (`license: apache-2.0`)** (`docs/RUN_LOG.md:544,3245`). With our public flagship and dataset repos public & ungated, reproduction runs **100% anonymously** with empty `HF_HOME`, unset `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN`, and `--anonymous` (`token=False`).
   - **Path B — Legitimate License-Acceptance Reproduction (If Upstream Gemma Becomes Gated):** If Google enforces Hub gating on a Gemma model repo, anonymous download raises an explicit `401/403` auth/gating error in `reproduce_eval.py` (fail-loud; never silently retries or embeds tokens). In that case, legitimate reproduction requires the reviewer to accept the upstream license on Hugging Face and supply their own read-only `HF_TOKEN` (omitting `--anonymous`), while our own flagship/dataset repos remain ungated and public.

### Exact Clean-Checkout Anonymous Reproduction Command (Stage B0, `$0.45` exp / `$0.69` cap)

Inside unmodified `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one `rtx-pro-6000` GPU:

```bash
rm -rf /tmp/edgethink_clean /tmp/edgethink_repro_out /tmp/edgethink_empty_hf
mkdir -p /tmp/edgethink_empty_hf
git clone --branch work https://github.com/johannn05/halo.git /tmp/edgethink_clean
cd /tmp/edgethink_clean
git checkout <PUBLIC_SUBMISSION_COMMIT_SHA>

env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HUB_TOKEN -u BASETEN_API_KEY \
  HF_HOME=/tmp/edgethink_empty_hf \
  python3 -u scripts/edgethink/reproduce_eval.py \
    --base-model google/gemma-4-E4B-it \
    --base-revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c \
    --trained-model johannn05/edgethink-gemma4-e4b-h3-qat-4 \
    --trained-revision <PUBLIC_MODEL_REV_SHA> \
    --eval-dataset johannn05/edgethink-gemma4-e4b-datasets \
    --eval-dataset-file eval/style_controlled_math_60.jsonl \
    --eval-dataset-revision <PUBLIC_DATASET_REV_SHA> \
    --seed 0 \
    --max-tokens 6144 \
    --max-num-batched-tokens 16384 \
    --concurrency 16 \
    --anonymous \
    --out-dir /tmp/edgethink_repro_out \
    --report_to=none
# Note: eval/style_controlled_math_60.jsonl (60 original Apache-2.0 math items) and eval/cal72_dev.jsonl
# contain direct prompt text under BOTH --mode pointer and --mode full dataset releases; use
# eval/dev_math.jsonl only if published in --mode full or reconstructed first.

# Confirm zero modifications inside checkout tree:
git status --short
```

---

## 5. Trajectory Scrubbing, Pinned Docker `trufflehog` (`:ro`) & Owner Review Gate

Run `scripts/edgethink/prepare_trajectories.py` (builds submission-only filtered/redacted staging directory outside git, writes `inclusion_exclusion_manifest.json` + `redaction_summary.json`, never stages raw logs in git):

```powershell
# 1. Dry-run discovery & inclusion/exclusion audit (zero files copied):
python scripts/edgethink/prepare_trajectories.py --dry-run

# 2. Build filtered & redacted staging directory OUTSIDE the git repository:
python scripts/edgethink/prepare_trajectories.py --out-dir "..\edgethink_trajectories_sanitized_staging"

# 3. Inspect manifests before scanning (verify unrelated sessions excluded & review all redactions):
Get-Content "..\edgethink_trajectories_sanitized_staging\inclusion_exclusion_manifest.json"
Get-Content "..\edgethink_trajectories_sanitized_staging\redaction_summary.json"

# 4. Run pinned Docker trufflehog with READ-ONLY mount (:ro) and fail-on-verified/unverified findings:
$STAGING = (Resolve-Path "..\edgethink_trajectories_sanitized_staging").Path
docker run --rm -v "${STAGING}:/pwd:ro" trufflesecurity/trufflehog:3.88.25 filesystem /pwd/trajectories --no-update --fail

# 5. MANDATORY OWNER MANUAL REVIEW: secret scanning alone is NOT sufficient.
#    Spot-check redacted transcripts for private paths, PII, unreleased ideas, or sealed items.
#    Only after owner sign-off, compress ONLY the `trajectories/` subdirectory and hash:
tar -czf "..\edgethink_trajectories_sanitized.tar.gz" -C "..\edgethink_trajectories_sanitized_staging" trajectories
Get-FileHash "..\edgethink_trajectories_sanitized.tar.gz" -Algorithm SHA256
(Get-Item "..\edgethink_trajectories_sanitized.tar.gz").Length
```

### Offline Plan B B1-Gate & Owner-Isolated Final-300 Pareto Scoring

After downloading Plan B campaign outputs outside git (`..\edgethink_plan_b_outputs\{b1,b2,b3,b4}`):

```powershell
# 1. Thursday PM — evaluate B1 Cal-72 gate, B1b trigger, and freeze policy SHA manifest BEFORE Final-300 seed reveal:
python scripts/edgethink/plan_b_report.py score-b1 --b1-dir "..\edgethink_plan_b_outputs\b1" --cal-gold artifacts/edgethink_eval/cal72_dev.jsonl --out "..\edgethink_plan_b_outputs\b1_gate_decision.json"

# 2. Friday PM — offline Final-300 grading (refuses gold/outputs inside repo, checks B1->B3 policy SHA parity + Holm CIs):
python scripts/edgethink/plan_b_report.py score-final --campaign-dir "..\edgethink_plan_b_outputs" --final-gold "..\owner_isolated\final300_gold.jsonl" --out-dir "..\edgethink_plan_b_outputs\final_report"
```

---

## 6. Preserved Limitations, Negative Results & Untested Future Work

- **Contamination Limitations:** All 25 owner-operated 5-level scans (`exact`, `normalized`, `fuzzy_13gram`, `near_duplicate`, `structural`) found `0` genuine duplicates (`3` `near_duplicate` flags adjudicated as `template_similarity`), **but automated scans do not prove universal absence of upstream pretraining overlap or deep semantic paraphrases**.
- **Frozen 710 Adaptive Selection Bias:** Frozen 710 was used across development iterations; Thursday's sealed `MATH-500` + `AIME 2024–2026` and untouched programmatic `Final-300` address dev selection bias without proving zero overfitting.
- **Negative Results Preserved:** `G1 v4` (`3c62e958...`, stopped step 75, `NOT_QUALIFIED`, `-14.00 pp` `dev_math`) and `G0 v5` (`85c3304d...`, stopped step 75, failed Gate C on 3-seed Frozen 710 + 2-seed `val160_v2`) remain archived as negative/exploratory controls.
- **Untested Future Opportunities:** Fresh on-policy `H3-QAT-4` hybrid SMPO (Prompt 21D SMPO ran on earlier Arm B-350, not `H3-QAT-4`) and Halo 1.3.0 native offline privileged-context self-distillation (`DistributedSelfDistillationTrainer`) on `H3-QAT-4` remain untested future work outside this frozen submission.
