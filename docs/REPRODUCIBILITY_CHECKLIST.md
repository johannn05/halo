# EdgeThink — Reproducibility & Release-Readiness Checklist

> **Status:** Final release compliance audit active on private `origin/work` (`final_review: false`, `public/final-submission` pending owner confirmation).  
> **Permanently Frozen Flagship:** **`H3-QAT-4`** (`johannn05/edgethink-gemma4-e4b-h3-qat-4@eaad65b60fe31dfd12a1c01374808e6a6cc85571`, `model.safetensors` `5,914,469,108 B`, SHA-256 `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`).  
> **Full External Retraining Readiness:** **`CPU_PREFLIGHT_VERIFIED_GPU_UNEXECUTED`** (zero unresolved private-artifact dependencies; isolated clean-checkout CPU preflight verified for dataset reconstruction, byte-exact calibration tokenization, byte-exact screen reconstruction, pack-only Stages 2 & 4, and all 4 stage CLI/handoff contracts; independent end-to-end GPU retraining has NOT been executed — see Section 2 & `logs/training_chain_verification_report.json`).

---

## 1. Release-Readiness Inventory

| # | Required Release Artifact | Current Status | Exact Path / Identifier | Remaining Owner Action |
|---:|---|---|---|---|
| 1 | **Final Flagship Checkpoint (`H3-QAT-4`)** | **PUBLIC & VERIFIED ANONYMOUSLY** | `johannn05/edgethink-gemma4-e4b-h3-qat-4@eaad65b60fe31dfd12a1c01374808e6a6cc85571` (`5,914,469,108 B`, SHA-256 `83f8829e...1d0a3`) | Authorize metadata-only `README.md` upload once final writeup URL is supplied (never modify or re-upload model weights). |
| 2 | **Training Recipe & Configs** | **CPU PREFLIGHT VERIFIED (GPU UNEXECUTED)** | `scripts/edgethink/retrain_h3.sh` (`MODE=hf_jobs` or `MODE=local`), `configs/edgethink/controls/sft_{stock_w4,h3_qat}_23_shortest_natural.yaml`, `scripts/edgethink/{build_dataset_release_bundle.py,calibration_rows.py,h3_qat_screen.py,conventional_w4_23.py,h3_affine_23.py,h3_qat_23.py,deploy_bench_22f.py}` | Zero private-artifact dependencies; external retraining requires only user compute + fresh `HF_BUCKET` (or `MODE=local`). Independent GPU retraining not executed. |
| 3 | **Training & Calibration Dataset (`shortest_natural_sft` + `calibration_rows_172`)** | **PUBLIC & VERIFIED ANONYMOUSLY** | `johannn05/edgethink-gemma4-e4b-datasets@b2af0a98947e03bc8df7c3d016f6dd23163c15e7` (`4,612` train + `137` held-out test + `172` cal + `150` `dev_math`, all 7 Dataset Viewer configs live, anonymous 0-diff SHA-256 reconstruction verified) | Authorize metadata-only `README.md` update once final writeup URL is supplied (preserve pinned data rev `b2af0a98...`). |
| 4 | **Public Anonymous Evaluation Harness (`reproduce_eval.py`)** | **PASS (`math590_public --seeds 0,1,2` PRIMARY; EQUIVALENCE VERIFIED)** | `scripts/edgethink/reproduce_eval.py` (byte-identical to anonymous repro commit `1b22d553bd064e9eeb96f4f828e935c6e828973c`). Owner-side full `math590` equivalence (`logs/owner_public_vs_archived_equivalence_math590_sanitized.json`) confirmed **`protocol_equivalence_established: true`**. Separate live anonymous seed-0 validations: P3 `math590_public` (`6b1f1f4d`, `18.00 min`: `H3` `71.19%`/`72.88%` vs `BF16` `63.56%`/`70.85%`); Attempt 2 `math500_public` (`6b1de1ee`, `14.97 min`: `H3` `78.00%`/`80.00%` vs `BF16` `69.80%`/`76.20%`). | None (ready for final judged branch). |
| 5 | **Environment & Protected-File Integrity** | **PASS** | Unmodified **Halo 1.3.0** (`hopper-1.3.0` / `vllm-0.32.0-1.3.0`), `base_commit e4048dd7cbbfbc71dacf58281fa0f9063675af9f`, `0` edits to `halo/`, `scripts/training/`, `pyproject.toml`, `uv.lock`; `14/14` frozen manifest hashes verified. | Preserve untouched Halo 1.3.0 baseline. |
| 6 | **Public MATH-500 Contamination Audit** | **PASS** | `docs/release_drafts/MATH500_CONTAMINATION_AUDIT.md`, `logs/math500_public_contamination_audit.json` (`0/4,612` train, `0/172` cal, `1/137` held-out test template hit; zero sealed gold accessed). | None (ready for public writeup citation). |
| 7 | **Coding-Agent Trajectories & TruffleHog v3.88.25** | **PUBLIC & VERIFIED ANONYMOUSLY** | `johannn05/edgethink-gemma4-e4b-datasets@a978af888b577ac6f06265be415d8c2195213f36` (`trajectories/edgethink_trajectories_sanitized_v2.tar.gz`, `55,684,255 B`, SHA-256 `dad5ddfc11dabdb745effff025e1a6ec1ab0deb8222fa368cf96be70ca909cd9`; `86` verified `halo-private` sessions, `102` excluded, `0` out-of-scope; `88,081` redactions; `0` residual verifier hits; TruffleHog `3.88.25` `--no-verification` exit `183`, `138/138` locally adjudicated false positives, `0` actionable secrets). | None (already populated in `competition/submission.yaml:trajectories`). |
| 8 | **Clean Public Fork Branch (`final-submission`)** | **PENDING OWNER CONFIRMATION** | Clean single-commit release branch `final-submission` off `base_commit e4048dd7cbbfbc71dacf58281fa0f9063675af9f` pushed identically to both `origin/final-submission` and `public/final-submission`. | Verify `halo-competition` GitHub App installed on BOTH `johannn05/halo-private` and `johannn05/halo`; authorize final push. |
| 9 | **Writeup, X Post, `builds_on`, `final_review`** | **OWNER ACTION REQUIRED** | `competition/submission.yaml` (`final_review: false`), `competition/SUBMISSION.md`, `docs/release_drafts/SCIENTIFIC_WRITEUP_DRAFT.md`, `logs/publication_chart_data.json` | Publish public HF Static Space writeup (`Team lead: @johannn05`, `"Platforms used"`), publish X post (`finetune.post`), and explicitly authorize `final_review: true` before Dec 13, 11:59 PM PT. |

---

## 2. Four-Stage Training-Chain Dependency & Sandbox Matrix (`CPU_PREFLIGHT_VERIFIED_GPU_UNEXECUTED`)

### A. Mandatory Training Inputs (Zero Private-Artifact Dependencies)
- **Track A — Reproducing `H3-QAT-4` from Released Traces (does NOT require Pilot B1 step 600):**
  1. **Base Model (Cat B):** `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` (public, anonymous verified).
  2. **Stage 0a — Dataset Reconstruction & Calibration Tokenization (Cat C, automated inside `retrain_h3.sh`):**
     ```bash
     python3 scripts/edgethink/build_dataset_release_bundle.py \
       --reconstruct-from-hf --dataset-repo johannn05/edgethink-gemma4-e4b-datasets \
       --dataset-revision b2af0a98947e03bc8df7c3d016f6dd23163c15e7 \
       --out-dir /tmp/edgethink_sft_rebuilt --save-arrow --tokenize-calibration
     ```
     Produces SHA-256-verified `shortest_natural_sft/train.jsonl` (`4,612`), `test.jsonl` (`137`), Arrow `shortest_natural_sft_dataset/`, `calibration/calibration_rows_172.jsonl` (`172`), **tokenized `calibration/calibration_rows.jsonl`** (exact byte-for-byte SHA-256 `0cf864e3ea1a575f5784797b82f683a6016c281ebdb83104b95d572d255c28c5`, `219,878` tokens), and `eval/dev_math.jsonl` (`150`).
  3. **Stage 0b — Step-125 Behavioral Screen Reconstruction (Cat C, automated inside `retrain_h3.sh`):**
     ```bash
     python3 scripts/edgethink/h3_qat_screen.py reconstruct --out /tmp/edgethink_sft_rebuilt/screen/screen.jsonl
     ```
     Reconstructs the exact 144-item screen (`48` DeepScaleR + `96` MMLU-Pro) anonymously from tracked `manifests/h3_qat_screen_sha256.json` + pinned public HF datasets (byte-exact SHA-256 `ab6ecb9c97cb4403d036f9d6e128401064b174b3d63a51f20c100ee26d7e27f8`; zero `logs/22f/*` required).
  4. **End-to-End 4-Stage Orchestrator (`scripts/edgethink/retrain_h3.sh`):**
     - HF Jobs mode: `HF_BUCKET="your-hf-user/your-private-bucket" bash scripts/edgethink/retrain_h3.sh`
     - Single-node restricted-sandbox mode (no HF Bucket): `MODE=local LOCAL_OUT_DIR=/tmp/edgethink_retrain_local bash scripts/edgethink/retrain_h3.sh`
     - Stages 2 & 4 run pack-only (`--stage pack`), requiring zero `logs/22f/*`, zero `stock_bf16.json`, and zero `sanity.json`. Stage 1→2→3→4 SHA-256 digests are extracted and propagated automatically with strict 64-hex cryptographic verification (never bypassed).
- **Optional / Separate Scope:**
  - **Track B — Regenerating the Original `1,419` Math Traces from Scratch (NOT required to reproduce H3 from released traces):** Recipe verified via `configs/edgethink/recipes/qad_w3_g64.yaml`, `configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json` (clip factors SHA-256 `07efb08d...`, snap `c8a33105...`), `scripts/edgethink/{hf_jobs_act_calibration.py,train_qad.py,modal_train_eval.py,sft_efficiency_data.py}` (`8` rollouts/group × `1,865` groups → `1,419` shortest valid rows). Pilot B1 step 600 itself is an unpublished internal QAD checkpoint.

### B. Judges' Restricted Sandbox & Partner-Service Compatibility
| Workflow | Restricted Sandbox Compatible? | HF Bucket / Partner Services Required | Verified Container / Hardware |
|---|---|---|---|
| **Primary Public Eval (`reproduce_eval.py`)** | **Yes** (zero tokens, `/tmp/...` only, `--seeds 0,1,2` primary) | **None** | `halo:vllm-0.32.0-1.3.0`, `1x RTX 6000 PRO` (`~38 min` paired 3-seed / `~18–20 min` per-model 3-seed; model evaluation exempt from 30-min cap; `18.00 min` live paired seed-0) |
| **4-Stage H3 Retraining** | **Yes (local-disk inner commands)** / HF Jobs mode uses user bucket | HF Jobs mode: user `--bucket <user>/<bucket>` (zero Modal/Baseten). Single-node restricted sandbox: invoke inner `train-job` / `run-job` subcommands on `/tmp/...` with zero HF Bucket. | `halo:hopper-1.3.0` (`1x H200`) + `halo:vllm-0.32.0-1.3.0` (`1x RTX 6000 PRO`) |
| **Supporting Adaptive CLI (`adaptive_infer_cli.py`)** | **Yes** with `--sandbox-mode local` | Optional (`--sandbox-mode baseten` uses user `BASETEN_API_KEY`) | `halo:vllm-0.32.0-1.3.0`, `1x RTX 6000 PRO` (`18/18 PASS` local) |
