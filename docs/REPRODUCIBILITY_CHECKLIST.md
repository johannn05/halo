# EdgeThink / Where the Bits Go — Reproducibility & Release-Readiness Checklist

> **Status:** Prepared overnight on CPU (`$0` spent). **Nothing published. `final_review` remains `false`.** Use this checklist to verify release readiness after the Wednesday, December 9 internal flagship freeze and before any push to the public fork (`public` = `johannn05/halo`) or Hugging Face Hub upload.

---

## 1. 13-Point Release Readiness Inventory

| # | Required Release Artifact | Current Status | Exact Path / Identifier | Blocking Action Before Final Submission |
|---:|---|---|---|---|
| 1 | **Final Flagship Checkpoint** | **READY (Outcome A: H3-QAT-4)** / *Pending (Outcome B: G1)* | Private HF: `johannn05/edgethink-h3-qat-4-fallback` (`model.safetensors` `5,914,469,108` B, SHA-256 `83f8829e...1d0a3`); Modal Volume `edgethink-runs:/checkpoints/h3_qat_ple_int4/` | Make chosen flagship public on Hugging Face with model card stating *"White Circle Halo Competition"* + Gemma Terms + Halo attribution. Never touch private fallback repo without copying to a clean public release repo. |
| 2 | **Training Recipe & Configs** | **READY (tracked)** | Outcome A: `configs/edgethink/controls/sft_h3_qat_23_shortest_natural.yaml` + `scripts/edgethink/h3_qat_23.py`; Outcome B: `configs/edgethink/wave_g_g1_curated.yaml` + `scripts/edgethink/wave_g_train.py` | Confirm exact recipe matches final flagship checkpoint and is referenced in `competition/submission.yaml` and `competition/SUBMISSION.md`. |
| 3 | **Training Dataset & Provenance** | **READY (Outcome A)** / *Gated on legal + audit (Outcome B)* | Outcome A: `shortest_natural_sft` (`manifests/training_mix_sha256.json`); Outcome B: `artifacts/wave_g_curated/g1_dataset_v3` (`1613dfab...`), `docs/WAVE_G_CURATED_SOURCE_ELIGIBILITY.md`, `docs/WAVE_G_CURATED_DATASET_CARD.md` | Publish final flagship training dataset(s) publicly on Hugging Face (with White Circle Halo Competition card & full attribution notices). If Outcome B, resolve `NuminaMath-1.5` statement rights first. |
| 4 | **Data Generation & Reconstruction Scripts** | **READY (tracked)** | `scripts/edgethink/{build_dataset_splits.py,build_training_pools.py,token_balanced_mix.py,finalize_training_mix.py,wave_g_curated.py,wave_g_train.py}` | Verify clean replay/reconstruction documentation references pinned revisions and SHA-256 checksums. |
| 5 | **Exact Commands & Seeds** | **READY (tracked)** | `configs/edgethink/final_evaluation_manifest.json` + `docs/WAVE_G_G1_FINAL_PREFLIGHT.md` | Fill final `run.command` and `finetune.eval_command` in `competition/submission.yaml` and test from a fresh clone on both `base_commit` and final branch inside `halo:vllm-0.32.0-1.3.0`. |
| 6 | **Evaluation Harness & Scorers** | **READY (tracked)** | `evaluation/`, `scripts/edgethink/{wave_g_verify.py,wave_g_val_eval.py,verified_solver.py,predictive_compression.py,reasoning_budget_eval.py,constrained_memory_eval.py}` | Ensure single-command `reproduce_eval.py` (or equivalent documented entry point) runs cleanly with `--report_to=none`, no private tokens, and writes outside repo tree (`/tmp/...`). |
| 7 | **Native Deployment & Pack Verification** | **READY (tracked)** | `scripts/edgethink/{h3_affine_23.py,h3_qat_23.py,memory_demo_23f.py}`; `verify-packed` confirms `258/258` layers exact and served digest == training snap digest | Include `verify-packed` SHA-256 verification and `compressed-tensors==0.17.0` + `vLLM 0.32.0` native Humming/Marlin kernel evidence in writeup. |
| 8 | **Environment Reproduction** | **READY (pinned)** | Trainer: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; Serving: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`; Base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`; `pyproject.toml` / `uv.lock` UNMODIFIED | Confirm zero edits to `pyproject.toml`, `uv.lock`, `halo/`, `scripts/training/`. |
| 9 | **Artifact Checksums & Hashes** | **READY** | `manifests/dataset_splits_sha256.json`, `manifests/training_mix_sha256.json`, `configs/edgethink/final_evaluation_manifest.json`, `logs/wave_g_curated/g1_v3_contamination_gate.json` | Publish final `SHA256SUMS` alongside public HF model & dataset repos. |
| 10 | **License & Attribution Notices** | **READY (drafted)** | `docs/WAVE_G_CURATED_SOURCE_ELIGIBILITY.md`, `docs/WAVE_G_CURATED_DATASET_CARD.md` (Apache-2.0, CC BY 4.0, MIT, ODC-By, Gemma Terms, Halo license) | Embed copy-ready NOTICE block in public HF model card, dataset card, and `competition/SUBMISSION.md`. |
| 11 | **Coding-Agent Trajectories** | **PENDING COLLECTION & SCAN** | Agents used: Claude Code + Antigravity (Google DeepMind) — record exact models in `competition/submission.yaml` `agents:` | Export session trajectories for this submission only; scan with `docker run --rm -v "$PWD:/pwd" trufflesecurity/trufflehog:latest filesystem /pwd/trajectories`; redact any hits; compress; upload to public HF repo if `> 10 MB` and link in `trajectories:`. Verify Claude Code `cleanupPeriodDays != 0`. |
| 12 | **Secret, PII & Repo Hygiene Scan** | **PASSING LOCALLY** | `python scripts/edgethink/gate12_probe.py check-env` verifies no `logs/`, `artifacts/`, or `CLAUDE.local.md` tracked; no symlinks/submodules; total changed files `<< 100 MB`, no file `> 10 MB` | Run final `git diff base_commit..HEAD --stat`, verify zero files `> 10 MB`, zero secrets/tokens/`.env` in history, and check `competition/submission.yaml` schema against `git show FETCH_HEAD:competition/submission.yaml`. |
| 13 | **Final Submission Docs, Writeup & X Post** | **PENDING OWNER** | `competition/submission.yaml` (`final_review: false`), `competition/SUBMISSION.md` (<= 1 page), public writeup (HF Space or Lovable), X post (`finetune.post`), `partner_tracks` section 6 | Complete sealed MATH-500 + AIME 2024–2026 evaluation, populate sections 1–3, 5, 6, 7 of `submission.yaml` and `SUBMISSION.md`, publish writeup & X post, push final branch to `public` (`johannn05/halo`), and flip `final_review: true` **only** when owner explicitly instructs before cutoff (`Dec 13, 11:59 PM PT` / internal freeze `Dec 9`). |

---

## 2. Pre-Push Final Manifest Self-Check Commands (Owner Reference)

```powershell
# 1. Verify submission.yaml schema matches upstream template keys
git fetch halo competition
git show FETCH_HEAD:competition/submission.yaml > $env:TEMP\template_submission.yaml

# 2. Verify no tracked local-only paths, secrets, or oversized files
python scripts/edgethink/gate12_probe.py check-env
git ls-files logs/ artifacts/ CLAUDE.local.md

# 3. Verify no file > 10 MB in working tree diff against base_commit
git diff --name-only e4048dd7cbbfbc71dacf58281fa0f9063675af9f..HEAD | ForEach-Object { if (Test-Path $_) { $s = (Get-Item $_).Length; if ($s -gt 10MB) { "$_ : $s bytes" } } }

# 4. Scan exported coding-agent trajectories before attaching/uploading
# docker run --rm -v "${PWD}:/pwd" trufflesecurity/trufflehog:latest filesystem /pwd/trajectories
```
