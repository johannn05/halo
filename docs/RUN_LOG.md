# Run Log

Chronological record of executed steps. Each entry lists the timestamp and
commit, files changed, the exact command with its result and key numbers, and
any warnings or open blockers.

## Compute & Experiment Ledger

One row per GPU job or paid compute session, newest last. Hours are GPU-hours (GPUs x wall-clock hours). The
ring-fence bucket names which of the three ring-fenced shares of the compute budget the job draws on:

- **55**: integration, pilots and training (55% of the budget);
- **30**: evaluation and clean-container reproduction, ring-fenced so training cannot spend it (30%);
- **15**: contingency (15%).

CPU-only steps on a workstation are not listed; they cost nothing and are in the entries below.

| Date | Platform | GPU SKU | Stage/Gate | Hours | Est. Cost | Ring-Fence Bucket [55/30/15] | Checkpoint/Artifact | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-12-02 | Modal | 1 x NVIDIA H100 80GB HBM3 | Gate 1-2, first live run (`check-env`, `probe-model`, `check-packed`) | 0.02 | ~$0.09 | 55 | `logs/modal_gate12_20261202T134828Z.json` (local); Volume `edgethink-runs:/gate12/20261202T134828Z/` | `check-env` passed; the two model steps failed at the model load, nothing measured on the model. Cost is 68.4 s in the function, about 85 s with the container start, at $3.95/h; Modal's bill is authoritative. |
| 2026-12-02 | Modal | none (4 CPU, 16 GiB) | Gate 1-2, `check-attn` on the meta device | 0 | <$0.01 | 55 | `logs/modal_attn_meta_20261202T143310Z_attn_meta.json` (local); Volume `edgethink-runs:/gate12/20261202T143310Z_attn_meta/` | Passed. The per-tower attention dictionary builds E4B under both labels; the single label reproduces the audio-tower failure. 50.9 s. |
| 2026-12-02 | Modal | 1 x NVIDIA H100 80GB HBM3 | Gate 1-2 (`check-env`, `probe-model`, `check-packed`) | 0.03 | ~$0.11 | 55 | `logs/modal_gate12_20261202T143452Z.json` (local); Volume `edgethink-runs:/gate12/20261202T143452Z/` | 3 of 3 steps passed on the real model: 258 wrapped linears, peak VRAM 56.3 GB (our optimizer) and 39.7 GB (Halo's), packed verdict `token_efficiency_only`. 81.5 s in the function, about 102 s with the container start. |
| 2026-12-02 | Modal | 1 x NVIDIA H100 80GB HBM3 | Gate 1 (`probe-resume`) | 0.04 | ~$0.18 | 55 | `logs/modal_gate12_20261202T143901Z.json` (local); Volume `edgethink-runs:/gate12/20261202T143901Z/` | Passed: losses and parameter checksum identical after a checkpoint, a fresh model and a resume. 155.1 s, about 161 s with the container start. |
| 2026-12-02 | Hugging Face Jobs | 2 x NVIDIA H200 (two `h200` jobs) | Gate 2, `probe-sync` | 0.15 | ~$0.73 | 55 | `logs/hf_probe_sync_*.log`, `logs/hf_probe_sync_jobs.json` (local); jobs `6b103ab82568543f63dd3e07` (vllm), `6b103abc219d723235d44d77` (trainer) | Failed before the first push on a defect of the probe (its scoring row has too few distinct tokens). Server reached, NCCL group formed, nothing measured. 279 s and 243 s. |
| 2026-12-02 | Modal | none (4 CPU, 16 GiB) | Gate 2, `check-push` on the meta device | 0 | <$0.01 | 55 | `logs/modal_meta_push.log` (local); Volume `edgethink-runs:/gate12/20261202T161006Z_push_meta/` | Passed. Halo's push over the wrapped model: 1,106 tensors, none renamed, 258 snapped once. 39.7 s. |
| 2026-12-02 | Hugging Face Jobs | 2 x NVIDIA H200 (two `h200` jobs) | Gate 2, `probe-sync`, second run | 0.21 | ~$1.04 | 55 | `logs/hf_probe_sync_attempt2_*` (local); `hf://buckets/johannn05/edgethink-runs/gate2/probe_sync.json`; jobs `6b10434d2568543f63dd4796` (vllm), `6b1043502568543f63dd47a1` (trainer) | Ran to the end: 41 of 47 checks passed, 6 `engine_took_the_keys` checks failed their tolerance. 12 pushes, mean 4.56 s. 381 s and 369 s. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 (11 container starts) | Teacher generation, vLLM as a Modal function | <=0.03 | <=$0.17 | 55 | none | Failed at container start, `No module named 'grpclib'`: Modal's function runtime does not start in Halo's vLLM image. Billed seconds not known, bounded here at 120. Generation moved to a Modal Sandbox. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Teacher generation for the math pool (vLLM), first run | 0.32 | ~$1.58 | 55 | `logs/modal_generate_train_math.log` (local); Volume `edgethink-runs:/generation/train_math/completions.jsonl` | 2,213 of 2,516 prompts answered at about 8,500 tok/s, then the workstation lost its connection and Modal stopped the ephemeral app with the sandbox in it. About 1,140 s, read from the log. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Teacher generation, the remaining 303 prompts | 0.15 | ~$0.75 | 55 | `logs/modal_train_eval_20261202T181145Z_generate.json` (local); Volume `edgethink-runs:/generation/train_math/completions_rest.jsonl` | Passed: 303 of 303, 1,011,515 tokens, 6,481 tok/s, 0 prompt-token mismatches. 544.4 s, of which 377 s server start. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Check B: 2-step distillation smoke and resume (`qad-smoke`) | 0.08 | ~$0.41 | 55 | `logs/modal_train_eval_20261202T185737Z_qad-smoke.json` (local); Volume `edgethink-runs:/train_eval/20261202T185737Z/` | Passed: Halo's distillation trainer and AdamWBF16, 258 wrapped linears, finite non-zero gradients on all, peak 56.2 GB reserved, step 2 after a resume identical in loss and weights. 298.0 s. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Check C: 2-step offline GRPO smoke (`grpo-smoke`), first attempt | 0.02 | ~$0.09 | 55 | `logs/modal_train_eval_20261202T190730Z_grpo-smoke.json`, `logs/modal_grpo_smoke.log` (local) | Failed in Halo's tokenizer before a model step, on a typing defect of our dataset rows. 66.3 s. Diagnosed, reproduced on a CPU, fixed in `1778797d`. |
| 2026-12-02 | Modal | none (8 CPU, 64 GiB) | `parse-recipes` (twice), `grpo-preflight`, `export-ptq`, `vllm-probe` | 0 | <$0.20 | 55 (export: 30) | `logs/modal_train_eval_*_{parse-recipes,grpo-preflight,vllm-probe}.json`, `logs/modal_export_ptq.log` (local); Volume `edgethink-runs:/checkpoints/w3_ptq_g128/` | All passed. 4 of 4 recipes parse; Halo's offline row path checked without a model; zero-shot W3 checkpoint exported, 258 of 258 layers on the grid. 86.0, 78.1, 76.3 and 249.2 s. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Check C: 2-step offline GRPO smoke (`grpo-smoke`) | 0.03 | ~$0.15 | 55 | `logs/modal_train_eval_20261202T192649Z_grpo-smoke.json` (local); Volume `edgethink-runs:/train_eval/20261202T192649Z/` | Passed: Halo's OfflineGRPOTrainer and AdamWBF16, 258 wrapped linears, batch-scaled advantages on 12 of 12 rows, finite non-zero gradients on all, peak 69.0 GB reserved. 110.7 s. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Gate 3 baseline, BF16 teacher, 710 retention prompts (vLLM) | 0.11 | ~$0.54 | 30 | `logs/modal_train_eval_20261202T193718Z_generate.json`, `logs/gate3_baselines_20261202.json` (local); Volume `edgethink-runs:/gate3_baselines/bf16/` | Passed: 710 of 710, 1,051,936 tokens, 7,055 tok/s, 7 at the token limit. 390.1 s. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Gate 3 baseline, zero-shot W3 g=128 checkpoint, 710 retention prompts (vLLM) | 0.14 | ~$0.70 | 30 | `logs/modal_train_eval_20261202T194237Z_generate.json`, `logs/gate3_baselines_20261202.json` (local); Volume `edgethink-runs:/gate3_baselines/w3_ptq_g128/` | Passed as a job: 710 of 710, 1,440,853 tokens, 6,854 tok/s, 61 at the token limit. The checkpoint scores near zero on all four suites. 507.5 s. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Memory check at 8,192 tokens, QAD and Path B offline GRPO (`vram-8192`) | 0.06 | ~$0.30 | 55 | `logs/modal_train_eval_20261202T205843Z_vram-8192.json` (local); Volume `edgethink-runs:/train_eval/20261202T205843Z/` | Passed: 58.0 GB reserved (QAD) and 68.2 GB reserved (offline GRPO) of 150 GB; limit 130 GB. The staged stop kept the planned schedule. 214.8 s. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Gate 4, Stage 4a, first launch (`qad-train --stop-at-step 250`) | 0.01 | ~$0.04 | 55 | `logs/modal_train_eval_20261202T210424Z_qad-train.json`, `logs/modal_qad_stage4a.log` (local) | Stopped before the model load: Halo refuses an output directory that is not empty, and the launcher had written its sidecar there. 31.9 s. Fixed in `adb0624d`. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Gate 4, Stage 4a: 250-step QAD pilot on `mix_75_25_v2` | 0.37 | ~$1.84 | 55 | `logs/modal_train_eval_20261202T210948Z_qad-train.json` (local); Volume `edgethink-runs:/runs/qad_w3_g128_v2/checkpoint-250` | Ran clean and stopped on a resumable checkpoint. Held-out loss 0.393 at step 50, 0.382 at step 250. 1,328.1 s, median step 3.70 s, peak 65.1 GB reserved. |
| 2026-12-02 | Modal | none (8 CPU, 64 GiB) | `parse-recipes`, `export-ckpt` (step 250), `compare-codes` | 0 | <$0.15 | 55 (export: 30) | `logs/modal_export_step250.log`, `logs/modal_compare_codes_step250.log` (local); Volume `edgethink-runs:/checkpoints/qad_w3_g128_step250/` | All passed. 258 of 258 layers of the step-250 export on the grid; 1.61% of its codes differ from the zero-shot checkpoint's. 97.5, 219.2 and 50.1 s. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Gate 4, Stage 4a: step-250 checkpoint on the 710 retention prompts (vLLM) | 0.14 | ~$0.69 | 30 | `logs/modal_train_eval_20261202T213837Z_generate.json`, `logs/gate4_stage4a_20261202.json` (local); Volume `edgethink-runs:/gate4/qad_step250/` | Passed as a job: 710 of 710, 1,749,590 tokens, 7,450 tok/s. The checkpoint fails the Stage 4a gate: dev_math 10.0%, IFEval 23.8%, BFCL 1.2%. Stage 4b not run. 497.1 s. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Teacher generation for the non-math pools of `mix_75_25_v3` (vLLM) | 0.21 | ~$1.03 | 55 | `logs/modal_train_eval_20261202T222858Z_generate.json` (local); Volume `edgethink-runs:/generation/onpolicy_v3/completions.jsonl` | Passed: 9,244 of 9,244 prompts, 5,004,301 tokens, 10,393 tok/s, 14 at the token limit, 0 prompt-token mismatches. 746.0 s. |
| 2026-12-02 | Modal | 1 x NVIDIA H200 | Micro-batch memory probe at 8,192 tokens (`vram-batch`) | 0.06 | ~$0.28 | 55 | `logs/modal_train_eval_20261202T231752Z_vram-batch.json` (local); Volume `edgethink-runs:/train_eval/20261202T231752Z/` | Passed: 60.6 GB reserved with 2 rows per micro-batch, 60.8 GB with 4; limit 125 GB. A first launch ended in 0.2 s on a setting our launcher refuses. 203.3 s. |
| 2026-12-02 | Modal | 3 x NVIDIA H200 (three runs in parallel) | Gate 4 on `mix_75_25_v3`: learning-rate sweep, 100 steps at 6e-5, 1.5e-4 and 3e-4 | 0.64 | ~$3.18 | 55 | `logs/modal_train_eval_sweep_lr*_qad-train.json`, `logs/lr_sweep_v3_20261202.json` (local); Volume `edgethink-runs:/runs/qad_w3_g128_v3_<rate>/checkpoint-100` | All three ran clean; none is eligible. Held-out loss at step 100: 0.531, 0.856, 1.296 (needed below 0.25; 1.110 before training). Hard stop, the full run was not started. 775.4, 750.9 and 764.6 s. |
| 2026-12-02 | Modal | none (8 CPU, 64 GiB) | `parse-recipes`; `export-ckpt` and `compare-codes` for the three arms | 0 | ~$0.25 | 55 | `logs/modal_sweep_export_*.log`, `logs/modal_sweep_codes_*.log` (local); Volume `edgethink-runs:/checkpoints/qad_v3_<rate>_step100/` | All passed. 258 of 258 layers of each export on the grid; 2.40%, 5.33% and 10.03% of the codes differ from the zero-shot checkpoint's. About 1,030 s in all. |
| 2026-12-03 | Modal | 4 x NVIDIA H200 (four runs in parallel) | Gate 4 on `mix_75_25_v3`: downward sweep, 100 steps at 5e-6, 1.5e-5, 3e-5 (beta2 0.999) and 1.5e-5 (beta2 0.95) | 0.79 | ~$3.95 | 55 | `logs/modal_train_eval_down_lr*_qad-train.json`, `logs/lr_sweep_v3_down_20261203.json` (local) | All four ran clean and qualify. Held-out loss at step 100: 0.265, 0.270, 0.318, 0.267 (1.006 before training). Winner 5e-6 / 0.999. 733.6, 705.2, 709.6 and 701.8 s. |
| 2026-12-03 | Modal | 1 x NVIDIA H200 | Gate 4 on `mix_75_25_v3`: the rest of the epoch at 5e-6 (steps 101 to 838) | 1.24 | ~$6.18 | 55 | `logs/modal_train_eval_v3_epoch1_qad-train.json` (local); Volume `edgethink-runs:/runs/qad_w3_g128_v3_5.0e-06_b2-0.999/checkpoint-838` | Ran to the end of the cosine schedule, every loss finite. Held-out loss 0.265 at step 100, 0.212 at 400, 0.196 at 838. 4,456.0 s; it evaluated every 25 steps and saved every 100 (restored from the checkpoint). |
| 2026-12-03 | Modal | none (8 CPU, 64 GiB) | `export-ckpt` and `compare-codes` for the four arms and the epoch-1 checkpoint | 0 | ~$0.35 | 55 (epoch-1 export: 30) | `logs/modal_down_export_*.log`, `logs/modal_v3_epoch1_export.log` (local); Volume `edgethink-runs:/checkpoints/qad_w3_g128_v3_epoch1/` | All passed; 258 of 258 layers of every export on the grid. Codes changed: 0.39%, 0.83%, 1.36%, 0.80% at step 100; 0.91% after the epoch. About 1,400 s in all. |
| 2026-12-03 | Modal | 1 x NVIDIA H200 | Gate 4: the epoch-1 checkpoint on the 710 retention prompts (vLLM) | 0.12 | ~$0.60 | 30 | `logs/modal_train_eval_generate_v3_epoch1_generate.json`, `logs/gate4_v3_epoch1_20261203.json` (local); Volume `edgethink-runs:/gate4/qad_v3_epoch1/` | Passed as a job: 710 of 710, 1,465,866 tokens, 7,420 tok/s. Gate 4 not passed: 3 of 8 criteria (dev_math 18.0%, IFEval 63.7%, MMLU-Pro 38.3%, BFCL 81.2%). 434.2 s. |
| 2026-12-03 | Modal | 1 x NVIDIA H200 | Teacher generation for `mix_75_25_v4` (vLLM): 4,200 fresh math, 3,000 instruction and 1,800 QA prompts | 0.59 | ~$2.95 | 55 | `logs/modal_train_eval_generate_onpolicy_v4_generate.json` (local); Volume `edgethink-runs:/generation/onpolicy_v4/completions.jsonl` | Passed: 9,000 of 9,000, 17,320,949 tokens, 9,350 tok/s, 195 at the token limit, 0 prompt-token mismatches. 2,129.2 s. |
| 2026-12-03 | Modal | 1 x NVIDIA H200 | Batch-of-8 check from `checkpoint-838` (`vram-batch`) | 0.06 | ~$0.29 | 55 | `logs/modal_train_eval_check_bs8_from838_vram-batch.json` (local) | Passed: 83.5 GB reserved with 8 rows of 8,192 tokens (limit 125 GB); held-out loss before the first step 0.1963, the v3 run's last value. 210.9 s. |
| 2026-12-03 | Modal | 1 x NVIDIA H200 | Run A: W3 g=128 scaled QAD on `mix_75_25_v4` from `checkpoint-838`, 2,051 steps at 1.5e-5 | 3.27 | ~$16.30 | 55 | `logs/modal_train_eval_runA_g128_v4_qad-train.json` (local); Volume `edgethink-runs:/runs/qad_w3_g128_v4_from838/checkpoint-2051` | Ran to the end, every loss finite. Held-out loss 0.196 at step 0, 0.225 at 250 (abort line 0.26), 0.155 at the end. 11,758.5 s; median step 5.07 s; peak 85.1 GB reserved. |
| 2026-12-03 | Modal | 1 x NVIDIA H200 | Run B (exploratory): W3 g=64 on `mix_75_25_v3` from the zero-shot student, 838 steps at 1.5e-5 | 1.15 | ~$5.72 | 55 | `logs/modal_train_eval_runB_g64_v3_qad-train.json` (local); Volume `edgethink-runs:/runs/qad_w3_g64_v3_diag/checkpoint-838` | Ran to the end, every loss finite. Held-out loss 0.618 at step 0, 0.156 at the end. A diagnostic: the locked grid is g=128. 4,124.3 s. |
| 2026-12-03 | Modal | none (8 CPU, 64 GiB) | `export-ptq` on g=64; `export-ckpt` and `compare-codes` for Run A and Run B | 0 | ~$0.22 | 55 (exports of the evaluated checkpoints: 30) | `logs/modal_runA_g128_v4_export.log`, `logs/modal_runB_g64_export.log` (local); Volume `edgethink-runs:/checkpoints/qad_w3_g128_v4_epoch1/`, `/checkpoints/qad_w3_g64_v3_diag/` | All passed; 258 of 258 layers of every export on its grid. Codes changed since zero-shot: 2.92% (Run A, g=128), 1.92% (Run B, g=64). About 880 s in all. |
| 2026-12-03 | Modal | 2 x NVIDIA H200 (two evaluations) | Gate 4: Run A and Run B checkpoints on the 710 retention prompts (vLLM) | 0.27 | ~$1.33 | 30 | `logs/gate4_runAB_20261203.json` (local); Volume `edgethink-runs:/gate4/qad_g128_v4_scaled/`, `/gate4/qad_g64_v3_diag/` | Both passed as jobs (710 of 710 each, 0 prompt-token mismatches). Gate 4 not passed by either: Run A 2 of 8 criteria, Run B 3 of 8. 473.6 and 484.4 s. |
| 2026-12-03 | Modal | 1 x NVIDIA H200 | Run C: W3 g=64 QAD on `mix_75_25_v4` from the master weights of Run B's `checkpoint-838`, 2,051 steps at 8e-6 | 2.72 | ~$13.59 | 55 | `logs/modal_train_eval_runC_g64_v4_qad-train.json` (local); Volume `edgethink-runs:/runs/qad_w3_g64_v4_from838/checkpoint-2051` | Ran to the end, every loss finite. Held-out loss 0.1562 at step 0, 0.1668 at 250 (abort line 0.19), 0.1307 at the end. 9,802.7 s; median step 4.17 s; peak 73.6 GB reserved. |
| 2026-12-03 | Modal | 1 x NVIDIA H200 | Gate 3 baseline on the active grid: the zero-shot `w3_ptq_g64` checkpoint on the 710 retention prompts (vLLM) | 0.13 | ~$0.67 | 30 | `logs/modal_train_eval_generate_w3_ptq_g64_generate.json` (local); Volume `edgethink-runs:/gate3/w3_ptq_g64/` | Passed as a job: 710 of 710, 1,457,721 tokens, 6,348 tok/s, 0 prompt-token mismatches. dev_math 1.3%, IFEval 40.0%, MMLU-Pro 12.1%, BFCL 34.4%. 482.6 s. |
| 2026-12-03 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Baseline A: the BF16 teacher on dev_math with the concise instruction (vLLM) | 0.10 | ~$0.26 | 30 | `logs/hf_vllm_concise_bf16.json` (local); `hf://buckets/johannn05/edgethink-runs/generation/concise_bf16/`; job `6b1130f4219d723235d64234` | Passed: 150 of 150, 466,069 tokens, 3,149 tok/s. Accuracy 56.0% against 52.7% with the plain prompt; A(2048) 30.7% against 20.0%. 342 s running. |
| 2026-12-03 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Baseline B: Google's `gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa` on the 710 retention prompts (vLLM) | 0.13 | ~$0.37 | 30 | `logs/hf_vllm_google_w4a16_ct.json` (local); `hf://buckets/johannn05/edgethink-runs/generation/google_w4a16_ct/`; job `6b1132d6219d723235d646fa` | Passed: 710 of 710, 1,182,558 tokens, 4,168 tok/s, 0 prompt-token mismatches. dev_math 35.3%, IFEval 83.8%, MMLU-Pro 64.2%, BFCL 83.8%. 485 s running. |
| 2026-12-03 | Modal | none (8 CPU, 64 GiB) | `export-ckpt` and `compare-codes` for Run C | 0 | ~$0.07 | 30 | `logs/modal_runC_g64_v4_export.log`, `logs/modal_runC_g64_v4_codes.log` (local); Volume `edgethink-runs:/checkpoints/qad_w3_g64_v4_epoch1/` | Both passed; 258 of 258 layers on the grid. 2.93% of the codes differ from the zero-shot `w3_ptq_g64` checkpoint's. 233.7 and 44.2 s. |
| 2026-12-03 | Modal | 1 x NVIDIA H200 | Gate 4: Run C's checkpoint on the 710 retention prompts (vLLM) | 0.12 | ~$0.61 | 30 | `logs/modal_train_eval_generate_runC_g64_v4_generate.json`, `logs/gate4_runC_20261203.json` (local); Volume `edgethink-runs:/gate4/qad_g64_v4_runC/` | Passed as a job: 710 of 710, 1,353,207 tokens, 7,103 tok/s. Gate 4 not passed: 3 of 8 criteria (dev_math 33.3%, IFEval 74.4%, MMLU-Pro 46.7%, BFCL 84.4%). The rollout floor is missed on dev_math and MMLU-Pro: no rollouts. 438.6 s. |
| 2026-12-03 | Modal | none (4 CPU, 8 GiB; then 2 CPU) | Staging for the sweep: Run C's BF16 master weights copied from the Volume to the private bucket, and a block-hash check of the Volume file | 0 | ~$0.27 | 30 | `logs/modal_stage_runC_master.json`, `logs/stage_runC_master_block_hashes.json` (local); `hf://buckets/johannn05/edgethink-runs/checkpoints/runC_master_bf16/` | Passed: 8 files, 15,882,477,500 bytes of weights in 79.4 s, bucket read back as private inside the container. The Volume file hashes the same twice; the workstation's earlier download of it had 4 corrupt 64 MiB blocks and was deleted. |
| 2026-12-03 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Diagnostic sweep, job `sweep1`: `runC_master_bf16`, `runC_w4_attn`, `runC_w4_o_down` on 390 prompts each (vLLM) | 0.37 | ~$1.03 | 30 | `logs/hf_sweep_sweep1.json` (local); `hf://buckets/johannn05/edgethink-runs/gate4_mixed_sweep/`; job `6b11b34f9a452457e186099e` | Passed: 3 of 3 variants, 390 of 390 each, 3,536,823 tokens. MMLU-Pro 57.1%, 45.4%, 52.1%; dev_math 38.0%, 32.7%, 34.7%. No training; the active grid is unchanged. |
| 2026-12-03 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Diagnostic sweep, job `sweep2`: `runC_w4_attn_down`, `runC_w4_mlp`, `runC_w4_all`, `stock_w4_ptq_g64` on 390 prompts each (vLLM) | 0.46 | ~$1.27 | 30 | `logs/hf_sweep_sweep2.json` (local); `hf://buckets/johannn05/edgethink-runs/gate4_mixed_sweep/`; job `6b11b4559a452457e1860af2` | Passed: 4 of 4 variants, 390 of 390 each, 4,546,794 tokens. MMLU-Pro 52.1%, 48.8%, 56.7%, 63.3%; dev_math 36.7%, 29.3%, 38.7%, 43.3%. The stock model at zero-shot `W4 g=64` is above every Run C variant. |
| 2026-12-03 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Clean-stock sweep, job `stock_cliff_a`: `stock_w3_mse_g64`, `stock_w3_ptq_g32`, `stock_w3_mse_g32` on 390 prompts each (vLLM) | 0.40 | ~$1.09 | 30 | `logs/hf_sweep_stock_cliff_a.json` (local); `hf://buckets/johannn05/edgethink-runs/gate4_mixed_sweep/`; job `6b11d4bbeac0109646aca7c7` | Passed: 3 of 3 variants, 390 of 390 each, 4,140,903 tokens. MMLU-Pro 32.9%, 20.4%, 45.8%; dev_math 8.7%, 1.3%, 1.3%. No training; the active grid is unchanged. |
| 2026-12-03 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Clean-stock sweep, job `stock_cliff_b`: `stock_w4_o_down`, `stock_w4_attn_down`, `stock_w4_mlp` on 390 prompts each (vLLM) | 0.37 | ~$1.01 | 30 | `logs/hf_sweep_stock_cliff_b.json` (local); `hf://buckets/johannn05/edgethink-runs/gate4_mixed_sweep/`; job `6b11d4c0eac0109646aca7cd` | Passed: 3 of 3 variants, 390 of 390 each, 3,716,363 tokens. MMLU-Pro 34.6%, 49.2%, 41.7%; dev_math 8.7%, 32.0%, 9.3%. All under the stock `W4` snap. |
| 2026-12-03 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Clean-stock sweep, job `stock_w4_ret`: the stock `W4 g=64` snap on the 320 IFEval and BFCL prompts (vLLM) | 0.08 | ~$0.21 | 30 | `logs/hf_sweep_stock_w4_ret.json` (local); `artifacts/gate4_mixed_sweep/stock_w4_ptq_g64_four_suites/` (local); job `6b11d4c29a452457e1862a43` | Passed: 320 of 320, 152,072 tokens. IFEval 79.4%, BFCL 86.3%; with the earlier two suites the snap meets every bar of the rollout floor. Not the active grid. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Three-way scorer, 1-row memory and forward check (teacher, Run C master, snapped student) | 0.04 | ~$0.10 | 30 | `logs/hf_pcd_three_way_sanity.json` (local); job `6b120b6b9a452457e186689c` | Passed: 8,192 positions, peak 20.6 GB, the output path equals each model's own logits, 258 linears equal `snap_weight` of the master. 132 s. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Diagnostic sweep, job `stock_attn_down_mse`: `stock_w4_attn_down_mse` on 390 prompts (vLLM) | 0.13 | ~$0.36 | 30 | `logs/hf_sweep_stock_attn_down_mse.json` (local); `hf://buckets/johannn05/edgethink-runs/gate4_mixed_sweep/`; job `6b120b6beac0109646aceeba` | Passed: 390 of 390, 985,069 tokens. MMLU-Pro 58.3%, dev_math 21.3% (relaxed 49.3%) at 3.684 bpw. 473 s. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Three-way scorer on 216 rows, 528,680 positions (Set A 130,598, Set B 398,082) | 0.09 | ~$0.25 | 30 | `logs/hf_pcd_three_way.json` (local); `hf://buckets/johannn05/edgethink-runs/pcd_diagnostics/three_way/`; job `6b120c599a452457e1866af4` | Passed: peak 28.1 GB. Spearman of `s` with `KL(pT||pQ)` 0.96 in both sets. 328 s. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Counterfactual forks, baseline: 60 training-domain math problems under Run C `W3 g=64` (vLLM), then the scorer on every sampled token | 0.14 | ~$0.38 | 30 | `logs/hf_pcd_baseline.json` (local); `hf://buckets/johannn05/edgethink-runs/pcd_diagnostics/baseline/`; job `6b120c5b9a452457e1866af8` | Passed: 60 of 60, 261,696 tokens, 20 correct, 14 truncated; 18,608 eligible forks. 502 s. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Counterfactual forks, branches: 240 continuations from 120 forks (vLLM, token-id prompts) | 0.12 | ~$0.32 | 30 | `logs/hf_pcd_branches.json` (local); `hf://buckets/johannn05/edgethink-runs/pcd_diagnostics/branches/`; job `6b120f209a452457e1866ca4` | Passed: 240 of 240, 603,340 tokens. High-`s`: 2 rescues, 3 harms of 60; matched lower-`s`: 5 and 5. 416 s. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Activation-weighted calibration, job `act_sanity`: moments, one snap (`stock_w4_attn_down_act`) and the teacher-KL probe, nothing served | 0.04 | ~$0.11 | 30 | `logs/hf_cal_act_sanity.json`, `artifacts/act_calibration/act_sanity/` (local); `hf://buckets/johannn05/edgethink-runs/calibration/act_sanity/`; job `6b122b77eac0109646ad264a` | Passed: 219,878 positions on 258 linears in 42 s, snap 41 s, probe 44 s. The teacher is at 0.0 nats from itself; the clipping factors give the snap back byte for byte. 148 s. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Activation-weighted calibration, job `act_full`: moments, six stock snaps probed on 32 held-out rows, `stock_w3_act_g32` and `stock_w4_attn_down_act` on 390 prompts each (vLLM) | 0.34 | ~$0.94 | 30 | `logs/hf_cal_act_full.json`, `artifacts/act_calibration/act_full/` (local); `hf://buckets/johannn05/edgethink-runs/calibration/act_full/` (moments, four clip-factor files, `checksums.json`); job `6b122c979a452457e1869e22` | Passed: 10 of 10 steps, 390 of 390 twice, 2,144,321 tokens. MMLU-Pro 50.8% and 55.4%; dev_math 15.3% and 34.0%. No training; the active grid is unchanged. 1,229 s. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | External baseline, evaluation only: `QUASAR-QAT/gemma-4-E4B-it-QUASAR-W4A16-G64@2847dd01` on the 710 frozen prompts (vLLM) | 0.12 | ~$0.32 | 30 | `logs/hf_vllm_quasar_w4a16_g64.json`, `artifacts/gate3_baselines/quasar_w4a16_g64/` (local); `hf://buckets/johannn05/edgethink-runs/generation/quasar_w4a16_g64/`; job `6b122cc39a452457e1869e4c` | Passed: 710 of 710, 1,068,824 tokens, 0 prompt-token mismatches. IFEval 81.9%, MMLU-Pro 65.0%, dev_math 52.0%, BFCL 88.8%. Never trained from. 421 s. |
| 2026-12-04 | Modal | none (CPU) | Pilots, staging: two clip-factor files, the moments and `checksums.json` from the bucket to the Volume; step-0 parity of both pilots on the real model (`export-ptq`) | 0 | <$0.30 | 55 | `logs/modal_fetch_act_full.json`, `logs/modal_train_eval_15b_step0_a_export-ptq.json`, `..._15b_step0_b1_export-ptq.json` (local); Volume `edgethink-runs:/calibration/act_full/`, `/checkpoints/pilot_a_w3_g32_act_step0`, `/checkpoints/pilot_b1_w4_attn_down_act_step0` | Passed: every file equal to `checksums.json`; both snaps equal their reference digests on 258 tensors. 20 s, 270 s and 279 s. Cost is a share of the day's CPU bill. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 | Pre-check 3a, first run: 50 steps against 25 + 25 resumed, Pilot A's schedule | 0.23 | ~$1.13 | 55 | `logs/modal_train_eval_15b_precheck_3a_precheck-resume_attempt1.json`, `logs/15b/precheck_3a_attempt1.log` (local); app `ap-DiNnAPljy14FNlsVnATq2D` | Failed at the resume on a launcher defect: the stock-snap check ran on the checkpoint's weights. Both fresh legs completed and were kept. 817 s. Fixed in `bcfe7e3e`. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 | Pre-check 3b: 5 steps of Pilot B1, checkpoint, health, export, probes | 0.10 | ~$0.51 | 55 | `logs/modal_train_eval_15b_precheck_3b_precheck-smoke.json` (local); Volume `edgethink-runs:/train_eval/15b_precheck_3b/`, `/runs/15b_precheck_3b/`; app `ap-xZ3H9UGgev0raRms4QtNWt` | Passed: step-0 snap equal to `stock_w4_attn_down_act`, 258 of 258 finite gradients at each step, 258 layers on the grid. 366 s. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 (Sandbox) | Pre-check 3b: vLLM reload of the step-5 export on 8 retention prompts | 0.08 | ~$0.40 | 55 | `logs/modal_train_eval_15b_precheck_3b_vllm_generate.json` (local); Volume `edgethink-runs:/generation/sanity8/`; app `ap-TvZIyJi4Ehraq7bqhfuPRK` | Passed: server ready in 241 s, 8 of 8 answered, 0 prompt-token mismatches. 291 s. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 | Pre-check 3a, second run from its third command: the resumed leg, the comparison, health and probes at steps 25 and 50 | 0.32 | ~$1.57 | 55 | `logs/modal_train_eval_15b_precheck_3a_precheck-resume.json`, `logs/15b/resume_parity_3a.json` (local); Volume `edgethink-runs:/train_eval/15b_precheck_3a/`, `/runs/15b_precheck_3a/`; app `ap-RJTEwixUmOs5FSdWu6cnny` | Passed, not bit-exact: learning rate identical at 50 steps, resume continued at step 26, gradients finite; two fresh processes already differ from step 3. 1,135 s, 537 s of it hashing checkpoints. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 | Pilot A: uniform `W3 g=32`, fixed `act` clipping factors, steps 1 to 400 of 974 | 0.52 | ~$2.59 | 55 | `logs/modal_train_eval_15b_pilot_a_to400_qad-train.json` (local); Volume `edgethink-runs:/runs/pilot_a_w3_g32_act/`, pinned `.../pinned/checkpoint-400`; app `ap-DttQWK8CJSKFntZLzH1vvV` | Held-out loss 0.2468 to 0.1084. Paused at step 400: MMLU-Pro 53.8%, inside the gray zone. 1,870 s. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 | Pilot B1: `W4` attention and `down_proj`, clipped `W3` on `gate_proj` and `up_proj`, steps 1 to 300 of 600 | 0.35 | ~$1.76 | 55 | `logs/modal_train_eval_15b_pilot_b1_to300_qad-train.json` (local); Volume `edgethink-runs:/runs/pilot_b1_w4_attn_down_act/`, pinned `.../pinned/checkpoint-300`; app `ap-SJNT6EuvlSziwi8BJGjFKi` | Held-out loss 0.1344 to 0.0740. Gate at step 300 met. 1,273 s. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 (three jobs) | Pilots: health, snapped export and two KL probes of Pilot B1 at steps 300 and 600 and of Pilot A at step 400 | 0.15 | ~$0.73 | 30 | `logs/modal_train_eval_15b_pilot_b1_step300_checkpoint-health.json`, `..._pilot_a_step400_...`, `..._pilot_b1_step600_...` (local); Volume `edgethink-runs:/checkpoints/pilot_*_step*`, `/train_eval/15b_pilot_*_step*/` | Passed: 258 of 258 layers on the grid each; KL from the teacher 0.0637, 0.0955 and 0.0591. 213 s, 158 s and 153 s. |
| 2026-12-04 | Modal | none (CPU, six jobs) | Pilots: three pinned checkpoint copies with SHA-256 lists; three snapped exports copied Volume to bucket | 0 | ~$0.90 | 30 | `logs/modal_train_eval_15b_pilot_*_pin*_pin-checkpoint.json`, `logs/15b/stage_*.log` (local); `hf://buckets/johannn05/edgethink-runs/checkpoints/pilot_*_step*` | Passed: each pinned copy identical to its source; each export's SHA-256 equal on both sides. The copies are $0.73 on the bill (`edgethink-stage-bucket`, with the fetch of the first row); the pins are an estimate. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 | Pilot B1, steps 301 to 600 from `checkpoint-300` | 0.38 | ~$1.88 | 55 | `logs/modal_train_eval_15b_pilot_b1_to600_qad-train.json` (local); Volume `edgethink-runs:/runs/pilot_b1_w4_attn_down_act/`, pinned `.../pinned/checkpoint-600`; app `ap-sQh3PziaCoT0uWxQIwiTtM` | Learning rate continuous at step 301 (2.706e-6), held-out loss 0.0740 to 0.0679. 1,355 s. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`, three jobs) | Pilots on the 710 frozen prompts (vLLM): Pilot B1 step 300, Pilot A step 400, Pilot B1 step 600 | 0.39 | ~$1.07 | 30 | `logs/hf_vllm_pilot_b1_step300.json`, `hf_vllm_pilot_a_step400.json`, `hf_vllm_pilot_b1_step600.json`, `artifacts/gate4_pilots/` (local); `hf://buckets/johannn05/edgethink-runs/generation/pilot_*`; jobs `6b1262b89a452457e186e438`, `6b126509eac0109646ad7b6d`, `6b12722ceac0109646ada22c` | Passed: 710 of 710 each. B1 step 300: 42.7 / 80.0 / 65.4 / 83.1 (`dev_math` / IFEval / MMLU-Pro / BFCL). A step 400: 38.0 / 76.2 / 53.8 / 83.8. B1 step 600: 49.3 / 78.1 / 62.5 / 83.8. 451 s, 488 s (after 1,308 s in the queue) and 463 s. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA H200 (`h200`) | Pilot A step 400 on the 710 frozen prompts, a second sample submitted as a fallback while the first was queued | 0.12 | ~$0.58 | 30 | `logs/hf_vllm_pilot_a_step400_h200.json`, `artifacts/gate4_pilots/pilot_a_step400_h200/` (local); job `6b1268f09a452457e186f752` | Passed: 710 of 710. 46.0 / 75.0 / 53.8 / 83.1. Not planned: both jobs ran. 418 s. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 | Pilot A, uniform `W3 g=32` with fixed `act` clipping factors: steps 401 to 974 from the pinned `checkpoint-400` | 0.74 | ~$3.69 | 55 | `logs/modal_train_eval_16_pilot_a_to974_qad-train.json` (local); Volume `edgethink-runs:/runs/pilot_a_w3_g32_act/`, pinned `.../pinned/checkpoint-800`, `.../pinned/checkpoint-974`; app `ap-s7A2nxPrK9TYuOUpdtMkBc` | Passed: held-out loss 0.1084 (reproduced at the resume) to 0.0983; learning rate 4.057e-6 at step 401, 1.7e-11 at 974. 2,662 s. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 (two jobs) | Pilot A: health, snapped export and two KL probes at steps 800 and 974 | 0.09 | ~$0.43 | 30 | `logs/modal_train_eval_16_pilot_a_step800_checkpoint-health.json`, `..._step974_...` (local); Volume `edgethink-runs:/checkpoints/pilot_a_w3_g32_act_step{800,974}`, `/train_eval/16_pilot_a_step*/` | Passed: 258 of 258 layers on the grid each; `KL(pT ‖ pQ)` 0.0871 and 0.0866. 158 s and 152 s. |
| 2026-12-04 | Modal | none (CPU, eight jobs) | Pins of Pilot A's `checkpoint-800` and `checkpoint-974`; two Volume audits; four Volume-to-bucket copies (B1's master weights for the packed probe, Pilot A's step-800 and step-974 exports, one of them refused for storage and repeated) | 0 | ~$0.95 | 30 | `logs/modal_train_eval_16_pilot_a_pin*_pin-checkpoint.json`, `logs/modal_train_eval_16_volume_usage*_volume-usage.json`, `logs/16/stage_*.log` (local) | Passed but for the first step-974 copy (the bucket's private storage was full; see the entry). `edgethink-stage-bucket` billed $0.76. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`, five jobs) | Pilot B1 steps 300 and 600 at sampling seeds 1 and 2, and BF16 at seed 0, on the 710 frozen prompts (vLLM) | 0.63 | ~$1.73 | 30 | `logs/hf_vllm_pilot_b1_step{300,600}_seed{1,2}.json`, `logs/hf_vllm_bf16_rtx_seed0.json`, `artifacts/gate4_pilots/` (local); jobs `6b12bd895f905d9800558ca7`, `6b12bda35f905d9800558cea`, `6b12bda3dccc34da944d93a6`, `6b12bdac5f905d9800558cf7`, `6b12bdb9dccc34da944d93d7` | Passed: 710 of 710 each. Three-seed means, step 600: 48.2 / 78.3 / 61.8 / 80.8; step 300: 43.3 / 77.7 / 62.1 / 79.0. BF16: 54.7 / 81.9 / 68.3 / 82.5. 424 to 467 s each. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | GRPO learning signal: 100 math problems x 8 rollouts from Pilot B1 step 600 (vLLM) | 0.17 | ~$0.47 | 55 | `logs/hf_vllm_grpo_signal_b1_step600.json`, `artifacts/grpo_signal/` (local); job `6b12c5045f905d980055a564` | Passed: 800 of 800, 2,826,338 tokens, 6,730 tok/s; 61% / 73% of groups with a gradient. 620 s. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`, two jobs) | Packed inference in unmodified vLLM 0.32: B1 step 600 as W3 codes in 4-bit words and as native W3/W4 | 0.15 | ~$0.42 | 55 | `logs/hf_packed_probe_b1_step600.json`, `artifacts/packed_probe/b1_step600/` (local); jobs `6b12c4f3dccc34da944dade8`, `6b12c67c5f905d980055aaca` | First job stopped at its import check (10 s). Second passed: W3-in-W4 loads with Marlin, 99.1% top-1 agreement; native 3-bit refused at weight load. 539 s. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`, two jobs) | Pilot A steps 800 and 974 on the 710 frozen prompts (vLLM) | 0.27 | ~$0.75 | 30 | `logs/hf_vllm_pilot_a_step{800,974}.json`, `artifacts/gate4_pilots/pilot_a_step{800,974}/` (local); jobs `6b12c726dccc34da944db562`, `6b12ca725f905d980055bc59` | Passed: 710 of 710 each. Step 800: 38.0 / 79.4 / 52.1 / 83.1; step 974: 46.0 / 76.9 / 52.9 / 86.3. 484 s and 493 s. |
| 2026-12-04 | Modal | none (CPU, six jobs) | Storage: two read-only verifications of the pinned checkpoints, their rotation copies and the bucket exports' originals; a Volume audit; two bucket-to-Volume copies of the Round-1 completions (one first refused for a missing `checksums.json`) | 0 | ~$0.15 | 55 | `logs/17/verify_storage.log`, `logs/17/verify_final.log`, `logs/17/volume_usage.log`, `logs/17/fetch_part{1,2}.log` (local) | Passed: 5 pinned checkpoints and 4 rotation copies identical by SHA-256; Volume 781 to 443.1 GiB after the authorized deletions; both completion files verified on the Volume. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 | GRPO from the lock: two offline GRPO steps of each arm on B1 `checkpoint-600`, a resume from step 1, an export (`grpo-b1-smoke`) | 0.18 | ~$0.89 | 55 | `logs/17/grpo_b1_smoke.log`, `logs/17/smoke/` (local); Volume `edgethink-runs:/train_eval/17_grpo_b1_smoke/` | Passed: KL to the run-start reference 0.0 at step 1 on both arms; advantages checked on 488 and 584 rows; 258 of 258 finite gradients; resume identical at step 2; peak 91.9 GB; export 258 of 258 on the grid. 643 s. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`, two jobs in parallel) | GRPO Round 1: 2,000 math problems x 8 rollouts from B1 step 600 (vLLM) | 2.27 | ~$6.24 | 55 | `logs/hf_vllm_grpo_round1_b1_step600_part{1,2}.json`, `artifacts/grpo_round1/` (local); Volume `edgethink-runs:/datasets/grpo_round1_b1_step600/`; jobs `6b12f756dccc34da944e6523`, `6b12f7635f905d980056554e` | Passed as jobs: 16,000 of 16,000, 0 failed, 0 prompt-token mismatches, 59.3M tokens. Readiness gate fails on format, 74.46% against 75%. 4,088 s and 4,080 s. |
| 2026-12-04 | Modal | none (CPU, nine jobs) | Round-1 slice: four token-alignment checks (`grpo-alignment`), a `verify-storage` of the uploaded slice and archives, two pins of `checkpoint-500`, two copies of the step-500 exports to the bucket | 0 | within the billed total | 55 | `logs/18/alignment*.log`, `logs/18/verify_uploads.log`, `logs/18/pin_*_500.log`, `logs/18/stage_*_500.log` (local) | Passed: 0 structural completions on the slice; 9 of 9 uploads equal to the local SHA-256; both pins `PINNED_IDENTICAL`; both exports copied with SHA-256. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 (four legs, two at a time) | Round-1 offline GRPO from B1 step 600, control and flagship: steps 1 to 500, then 501 on until the emergency stop (control at 1,038 of 1,149, flagship at 1,000 of 1,312) | 3.75 | ~$18.71 | 55 | `logs/18/{control,flagship}_to500.log`, `logs/18/control_to_final.log`, `logs/18/flagship_to_sctrl.log`, `logs/18/curve_*.csv` (local); Volume `edgethink-runs:/runs/grpo_b1_r1-{control,flagship}/`; apps `ap-c0fE5vsOUWxOGAhqBxM6YQ`, `ap-Nb6e8UsQ3S0kT3nr9wo3Af`, `ap-RtKwwSOiJEIeDg8dgg9ATh`, `ap-UrQBL9nuHeCzGuoiuTkzyL` | Guards met (KL 0 at step 1, reference restored on resume, the cosine continuous). Both policies drifted from step ~200 (KL x100, grad norm x5) and collapsed in long generation; stopped by the research lead. 4,616, 4,655, ~2,200 and ~2,030 s. |
| 2026-12-04 | Modal | 1 x NVIDIA H200 (two jobs) | Health, snapped export and two KL probes of each arm's `checkpoint-500`, with drift from B1 step 600 (`checkpoint-health --reference`) | 0.10 | ~$0.49 | 55 | `logs/18/health_{control,flagship}_500.log` (local); Volume `edgethink-runs:/checkpoints/grpo_b1_r1_{control,flagship}_step500`, `/train_eval/18_health_*_500/` | Passed as jobs: 258 of 258 layers on the grid; `KL(pT ‖ pQ)` 0.1596 and 0.2890 against B1's 0.0591. 179 s and 172 s of commands. A first flagship attempt failed on the workstation before any job started. |
| 2026-12-04 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`, three jobs) | Control `checkpoint-500` on the 710 frozen prompts (vLLM); flagship `checkpoint-500` twice | 0.21 | ~$0.58 | 55 | `logs/18/hf_control_step500.log`, `logs/18/hf_flagship_step500*.log`, `artifacts/grpo_r1_eval/control_step500/` (local); jobs `6b133f76dccc34da944f924f`, `6b1342225f905d9800578203`, `6b1344805f905d9800578cc8` | Control: 710 of 710, `dev_math` 17.3%, MMLU-Pro 41.7%. Flagship: the first ended in `ERROR` after 26 s with no model in the bucket; the second was cancelled by the emergency stop after ~228 s. 507 s for control. |
| 2026-12-05 | Modal | none (CPU, 15 jobs) | Prompt 18b Stage 0 verification and Volume audit, the pilot-slice token check, pins, and the six bucket copies of the gate and final exports; Prompt 19 pins, two bucket copies and the snap digest of Pilot A step 974 | 0 | $1.55 Track A + $0.56 Track B | 55 | `logs/18b/verify_before_delete.log`, `logs/18b/stage_*.log`, `logs/18b/pin_*.log`, `logs/19/pin_*.log`, `logs/19/snap_digest_a974.log` (local) | Passed: 7 pins verified before deletion; 0 structural mismatches on the pilot slice; snap `81a245f0...d162` measured. The bucket copies cost about $0.24 each, not the ~$0.05 assumed: the main cause of Track A's Modal overrun. |
| 2026-12-05 | Modal | 1 x NVIDIA H200 (Track A: six legs, four gate jobs, two health checks) | Prompt 18b: the stabilized GRPO pilot on B1 step 600, both arms to steps 50 and 100 (gated) and to the end of the 450-group epoch (135 and 154 steps) | 1.41 | $7.99 billed (legs $6.75, gates $0.72, health $0.53) | 55 | `logs/18b/*_to50.log`, `*_to100.log`, `*_to_end.log`, `gate_*`, `health_*_final.log`, `telemetry_*.csv` (local); Volume `edgethink-runs:/runs/grpo_b1_r1b_pilot-{control,flagship}/` | Passed every gate (KL ~0.003, 0 broken probe completions); finals healthy but within B1's noise; 0.08% of codes changed. **Track A Modal total $9.54 against the $8.00 cap.** |
| 2026-12-05 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`, six jobs) | Prompt 18b: four 24-prompt gate probes and the two finals on the 710 frozen prompts | 0.63 | $1.72 | 55 | `logs/18b/hf_*.log`, `artifacts/grpo_pilot18b/` (local) | Passed: 6 of 6 completed. |
| 2026-12-05 | Modal | 1 x NVIDIA H200 (Track B: two runs, two health checks) | Prompt 19: OPD and continued-QAD control, 500 steps each, fresh from Pilot A's pinned `checkpoint-974` | 1.36 | $7.60 billed (runs $7.09, health $0.50) | 55 | `logs/19/opd_train.log`, `control_train.log`, `health_*.log` (local); Volume `edgethink-runs:/runs/{opd_w3_g32,qad_w3_g32_control}_pilot_a974/` | Passed: held-out loss 0.0955 and 0.0953; start snap checked; 258 of 258 on the grid. Track B Modal total $8.16 against the $11.00 cap. |
| 2026-12-05 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`, nine jobs) | Prompt 19: 2,300 W3 student traces; Pilot A step 974 seeds 1 and 2; OPD and control, three seeds each | 1.52 | $4.18 | 55 | `logs/19/hf_*.log`, `artifacts/training_mix/opd_w3_g32/`, `artifacts/opd_w3_eval/`, `artifacts/gate4_pilots/pilot_a_step974_seed{1,2}/` (local) | Passed: 9 of 9 completed; 2,300 of 2,300 traces. |
| 2026-12-05 | Modal | 1 x NVIDIA H200 (five apps) | `#21B2`: Pre-Gate B snap, moments and KL screen; Gate #4 QAD smoke; 250-step affine W3 QAD in two legs; pin and export of step 250 | 0.82 | $5.10 billed (workstream total; the five apps list $4.60) | 55 | `logs/21b2/` (local, archived with SHA-256); Volume `edgethink-runs:/runs/qad_21b2_affine_w3/pinned/checkpoint-250`; apps `ap-kor3fDPgdU35DNG9iWzKd8`, `ap-jRqEVYps6QxpKcEMADar0k`, `ap-FIkxa0aKLDbdEg1gmFF6QJ`, `ap-bVyeoY5D0NSdQ1KhP7OQvv`, `ap-b8q2oMxf2l0J4ceMm3v27B` | Passed as jobs: held-out distillation loss 0.11890 to 0.07680; `KL(pT||pQ)` 0.1032 to 0.0667. 260.7, 502.4, 972.0, 902.5 and 310.0 s. |
| 2026-12-06 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`, two jobs) | `#21B2`: Pre-Gate B 390-prompt screen of Arm B-350 on `5c_nosmooth`; step 250 on the 710 frozen prompts, seed 0 | 0.26 | $0.71 | 30 | `logs/21b2/pregate_b_init_screen.json`, `logs/21b2/scores_21b2.json` (local); jobs `6b1498da5f905d98005d3e3e`, `6b14aa415f905d98005d8c7e` | Screen failed its relaxed gate (+2.67 pp against +3.0). Step 250: 710 of 710, `dev_math` 44.00% strict / 52.67% relaxed; verdict `CLEAN_NO_GO_STOP_AT_SEED0`. 460 s and 474 s. |
| 2026-12-06 | Modal | none (8 CPU, 16 GiB, two apps) | Diagnostic B: directional boundary-distance audit of 258 decoder linears over four checkpoint pairs | 0 | $0.15 | 55 | `logs/21_diag/diag_b_boundary_report.{md,json}` (local); apps `ap-f0buGBLmmz1fMI8CLXWGQk`, `ap-SPFH7Fi6YcTXODNDTwKJeX` | Passed: 5 checkpoints verified by SHA-256; sign alignment within 0.13 pp of the permutation null. The first app (pure Python) was stopped; the second (C99 + OpenMP) took 375.6 s. |
| 2026-12-06 | Modal | none (CPU, one app) | `#21Q` Stage 0: retrospective counterfactual of the three initializations on `#21B2`'s step-250 displacement | 0 | $0.13 | 55 | `logs/21q/` (local, archived with SHA-256); app `ap-T92r7UEFbaK6J2z39NlCE1` | Passed: step-0 parity 258 of 258; flips 0.3772% (A), 0.0001% (B), 0.7033% (C). 881.6 s. |
| 2026-12-06 | Modal | 1 x NVIDIA H200 (five apps) | `#21Q` Stage 1: 100 QAD steps of Arms A, B and C (C twice: the first run was interrupted at step 35 by the workspace spend limit), and the shared 32-row KL probe | 1.03 | $5.68 billed ($2.06, $1.33, $0.56, $1.39, $0.33) | 55 | `logs/21q/qep_arm_{orig,centered,dither}.json`, `logs/21q/probe_rows.jsonl` (local); Volume `edgethink-runs:/runs/qep_21q/{orig,centered,dither}/checkpoint-100`; apps `ap-ivjK8frGKDJV8zHvmPF1Ga`, `ap-iChoClnt2eSzV4tvLg9oUa`, `ap-6lKAT0N4vrXsBaXIeFERB5`, `ap-0OVAXUofWHHuB9ooB3b28K`, `ap-7u3OAXIGRvARhrrUFJrLOX` | Passed: held-out distillation loss -28.25% (A), -0.07% (B), -27.22% (C); `KL(pT||pQ)` 0.07453, 0.10312, 0.07462 from 0.10320. 1,317.5, 856.6, ~435, 895.3 and 203.3 s. |
| 2026-12-06 | Modal | 1 x NVIDIA H200 (two apps) | `#21Q` Arm D (`centered_highlr`, lr 6e-5): five-step preflight, then the matched 100-step run | 0.30 | $1.81 billed ($0.47, $1.34) | 55 | `logs/21q/qep_arm_d_preflight.json`, `logs/21q/qep_arm_centered_highlr.json` (local); Volume `edgethink-runs:/runs/qep_21q/centered_highlr/checkpoint-100`; apps `ap-zcWhLzGO4pK5IsAdf7Yh7G`, `ap-F5ndC9MUKeun8Ju5PBUCuV` | Passed: weight decay 0.0 at every step; held-out distillation loss -12.32% (43.5% of Arm A's gain). The KL probe was not run: gross `#21Q` $7.62 left no room under the $7.85 abort. 198.8 s and 873.7 s. |
| 2026-12-06 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`, five jobs) | `#21F`: hybrid Arm B + INT8 PLE and its Marlin fallback; stock W4 + INT8 and INT4 PLE; stock BF16 plain and concise; QUASAR; hybrid + INT4 PLE. Pack, live dispatch gate, 710 frozen prompts (seed 0), three warmed streaming trials at `c=1` and `c=32` | 2.04 | $5.62 | 30 | `logs/22f/` (local; `archives/22f/` in the bucket); bucket `deploy_22f/{hybrid,quasar,stock_controls,bf16_anchors,hybrid_int4}/`; jobs `6b15d96bdccc34da945b489b`, `6b15d9a5dccc34da945b493f`, `6b15db365f905d980062d9ba`, `6b15db6e5f905d980062db2a`, `6b15e4445f905d9800630aa7` | Passed: all gates, 0 failed requests. Hybrid 7.19 GiB, `dev_math` 56.67% strict / 57.33% relaxed, 2,674 tokens/s at `c=32`; stock W4 + INT8 PLE 7.49 GiB, 42.67% / 55.33%; stock BF16 46.67% / 56.67%. 1,818, 1,080, 1,897, 1,845 and 715 s. |
| 2026-12-06 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`, one job) | `#21F`: seeds 1 and 2 of the hybrid Arm B + INT8 PLE on the 710 frozen prompts | 0.24 | $0.65 | 30 | `logs/22f/three_seed_hybrid.json` (local); bucket `deploy_22f/seeds/`; job `6b15e49c5f905d9800630cc2` | Passed: 710 of 710 twice. Three seeds: 54.4 ± 2.0% strict, 56.0 ± 1.2% relaxed, MMLU-Pro 60.8 ± 1.9%. 853 s. |
| 2026-12-07 | Modal | 1 x NVIDIA H200 | Wave 1A: `#21Q` two-endpoint full-vocab KL probe (`step0_centered`, `step100_centered_highlr`) | 0.04 | <=$0.44 (timeout bound; hourly bill not posted when written) | 55 | `logs/21q/qep_probe_arm_d.json`, `logs/21q/qep_probe_four_arm.json` (local); app `ap-YGZjr3wiLS4SrQtfl6q2t4` | Passed, 126.3 s. Arm D `KL(pT||pQ)` 0.09108, restoration 42.10% `[39.01, 44.98]`; `step0_centered` `KL(pT||pM)` 0.10320 measured. `#21Q` closed. |
| 2026-12-07 | Modal | none (4 CPU, 32 GiB sandbox; CPU copy) | Wave 1B: pack the uniform-W3 anchor (Arm B-350, `5c_nosmooth`) and stage the packed file to the bucket | 0 | $0.2454 billed ($0.0643, $0.1811) | 30 | Volume `edgethink-runs:/checkpoints/packed_22f_arm_b_affine_w3_ple_int8` (`model.safetensors` `58372df6...52ef`, 6.59 GiB); apps `ap-CW41tIn5sLIhkJfjLi9XEG`, `ap-tYZruPqkgwE0Ip7uflzZLa` | Passed: 258/258 on grid, decoder digest `785d7c7e...bbf6`, every file hash-checked on the Volume. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Wave 1B: uniform-W3 anchor + INT8 PLE, dispatch gate, 710 frozen prompts (seed 0), serving trials at `c=1` and `c=32` | 0.33 | ~$0.92 (1,203 s at $2.75/h) | 30 | `logs/22f/anchor_w3/`, `logs/22f/bench/pregate/` (local); job `6b1618a1dccc34da945c4395` | Passed: 710 of 710, Humming on all fused decoder linears, 7.17 GiB resident. Strict 54.00%, boxed 87.3%. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (`rtx-pro-6000`) | Wave 1C: seeds 1 and 2 of Arm B Marlin + INT8 PLE, stock W4 + INT8 PLE and stock BF16 on the frozen queues | 0.65 | $1.79 (2,337 s) | 30 | `logs/22f/three_seed_baselines.json` (local); bucket `deploy_22f/seeds_baselines/`; job `6b161591dccc34da945c3c23` | Passed: six evaluations, 710 of 710 each; seed-0 manifest gate passed for all three targets. |
| 2026-12-07 | Modal | 1 x NVIDIA H200 | Prompt 23: 5-step native fixed-affine SFT smoke, arm `cpdi`, from the packed anchor | 0.06 | ~$0.51 (bound: 219.5 s x $0.00156 + $0.17; not posted when written) | 55 | `logs/23_cpdi/` (local); app `ap-6teW799fR8yp3uDGAJR9O8` | Passed: finite losses, 0 buffer drift on 258/258, step-0 digest `785d7c7e...bbf6`, peak 89.2 GB reserved, checkpoint read back equal. |
| 2026-12-07 | Modal | 3 x NVIDIA H200 (three apps, in parallel) | Prompt 23 CPDI sweep: 350 fixed-affine SFT steps each of `orig`, `centered`, `cpdi` (one cosine schedule, checkpoints 125 and 350) | 1.95 | $10.45 billed ($3.48, $3.54, $3.44) | 55 | `logs/23_cpdi/modal_23_sweep23_*_train-arm_*.json` (local); Volumes `edgethink-runs:/runs/affine_sft_23_orig`, `edgethink-public-23b:/runs/affine_sft_23_{centered,cpdi}`; apps `ap-XrEKNxV5f8GXA3dwpD91Sc`, `ap-tPIRTSmZRNQhwxT6h4clBl`, `ap-zex46Eb944A3Ab1wQeWO3d` | Passed: 350/350 steps each, 0 non-finite events, 258/258 buffers invariant. Eval loss 0.4526 to 0.4131 (`orig`), 0.4525 (`centered`), 0.4119 (`cpdi`). |
| 2026-12-07 | Modal | none (CPU sandboxes) | Prompt 23: pack five sweep checkpoints on their own Volumes and stage each to the bucket | 0 | ~$0.38 billed (pack app less the anchor's $0.0643) | 30 | Volumes `.../checkpoints/packed_23_affine_sft_23_*_ple_int8` | Passed: arm-record decoder digests matched, 258/258 scales and zero points equal to the anchor's. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 (five jobs, in sequence) | Prompt 23: 710 frozen prompts (seed 0) for `cpdi`-350 and `orig`-350 with serving trials; `centered`-350, `cpdi`-125, `orig`-125 eval only | 1.06 | $2.92 (3,827 s) | 30 | `logs/23_cpdi/{scores,bench,paired_contrasts_seed0.json}` (local); jobs `6b16368adccc34da945c84c2`, `6b1644695f905d9800640ac7`, `6b1649c0dccc34da945c9ad7`, `6b164c4a5f905d9800641542`, `6b164ee9dccc34da945ca0d5` | Passed: 710 of 710 each. No arm moved behavior off the anchor; uniform W3 does not advance. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Prompt 23 depth-vs-breadth sentinel: uniform affine W3 and Arm B Marlin at K=1/2/4 under 16,000 tokens per problem | 0.97 | $2.66 (3,487 s) | 30 | `artifacts/sentinel_23/`, `logs/23_sentinel/` (local); job `6b1656f65f905d9800641d9a` | Passed: 2,100 saturated completions, 0 failed. No precision-by-K interaction detected. Row added on the 2026-12-07 record check. |
| 2026-12-07 | Hugging Face Jobs | none (`cpu-upgrade`) | Wave A2: static check of the two ECN auditor candidates in the vLLM image | 0.01 | <$0.01 (43 s) | 30 | `logs/23_ecn/inspect_auditor.log` (local); job `6b167956dccc34da945cca3d` | Passed: both architectures registered, MXFP4 and harmony importable. No weights loaded. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave A2: ECN auditor pilot, `openai/gpt-oss-120b` on the 30 reference cases | 0.07 | $0.20 (260 s) | 30 | `artifacts/ecn_audit_23/pilot/` (local); bucket `ecn_audit_23/pilot/`; job `6b167e3edccc34da945ccf33` | Ran, 30 of 30 answered, primary auditor (no fallback). **Frozen gate failed:** precision 8/13 = 0.615, 1 Stratum C false accept, recall 8/8. ECN stopped. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave A4: deterministic parity probe, hybrid against Arm B Marlin (16 prompts, temperature 0, one at a time) | 0.15 | $0.41 (531 s) | 30 | `artifacts/deploy_22f/parity/`, `logs/23_a3a4/parity_contrast.json` (local); job `6b167e16dccc34da945ccf13` | Passed: top-1 agreement 0.9937 over 3,337 aligned positions, mean abs log-prob difference 0.0098, 15 of 16 greedy continuations identical. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave A3: hybrid INT4 PLE, seeds 1 and 2 of the frozen 710 prompts, then `c=1` / `c=32` serving | 0.36 | $1.00 (1,310 s) | 30 | `artifacts/deploy_22f/arm_b_mixed_w3w4_ple_int4_seed{1,2}`, `logs/23_a3a4/int4_three_seed.json`, `logs/22f/scores/arm_b_mixed_w3w4_ple_int4_plain.serving_scored.json` (local); job `6b167ddc5f905d9800644003` | Passed, every part ran, 0 failed requests. No three-seed contrast against INT8 PLE excludes zero. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA H200 | Wave B: 5-step smoke of the conventional W4 training job (`--stop-at-step 5`) | 0.06 | $0.30 (216 s) | 30 | `artifacts/conv_w4_23/smoke/` (local reports); job `6b1681f25f905d98006442bb` | Passed end to end: step-0 snap digest equals the reference, 258/258 gradients, master staged and hashed, 1,818 other tensors equal to stock. Its step-5 master was removed from the bucket before the full run. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA H200 | Wave B: conventional W4 training, stock Gemma 4 E4B, symmetric W4 g=64 live absmax, `shortest_natural_sft`, 350 steps | 0.44 | $2.20 (1,581 s) | 30 | bucket `conv_w4_23/train/decoder_master.safetensors` (7,780,467,752 bytes, sha256 `acb4226f...9b55`), second copy on Volume `edgethink-runs:/masters/conv_w4_23/`; `artifacts/conv_w4_23/train/` (local reports); job `6b1683805f905d98006443f4` | Passed: held-out loss 0.3981 to 0.3657, final snap `ef0cd7f8...56ad`, 1,818 other tensors equal to stock. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave B: conventional W4 with INT8 PLE (W4-8), frozen 710 prompts seed 0, `c=1` / `c=32` serving | 0.26 | $0.72 (949 s) | 30 | `artifacts/conv_w4_23/deploy/`, `logs/23_w4/` (local); job `6b168a0adccc34da945cd92f` | Passed: served decoder digest equals the trained snap; math 56.0, IFEval 81.3, MMLU-Pro 67.5, BFCL 88.8; 6.989 GiB. |
| 2026-12-07 | Modal | none (4 CPU) | Wave B: second copy of the W4 master, bucket to Volume, SHA-256 checked | 0.02 | ~$0.25 (estimate, one 7.78 GB copy; Modal's bill is authoritative) | 30 | Volume `edgethink-runs:/masters/conv_w4_23/decoder_master.safetensors`; `logs/23_w4/master_volume_copy.json` (local) | Passed: SHA-256 on the Volume equals the training record's. 68.9 s. |
| 2026-12-07 | Hugging Face Jobs | none (`cpu-upgrade`, two jobs) | Wave C: static check of the two-grid `quantization_config` in the vLLM image | 0.01 | <$0.01 (24 s; the first attempt failed at start) | 30 | `logs/23c/preflight.log` (local); jobs `6b168a5ddccc34da945cd957`, `6b168a785f905d98006448c9` | Passed: every check, compressed-tensors 0.17.0 and vLLM 0.32.0. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave C: native compatibility smoke of `conv_w4_h3_affine_ple_int8` (moments, pack, reference gate, serve probe) | 0.11 | $0.31 (402 s) | 30 | bucket `conv_w4_23/wave_c/{smoke__h3_affine_ple_int8,calibration}/`; `artifacts/conv_w4_23/wave_c/smoke/report.json` (local); job `6b168be8dccc34da945cdb6f` | Passed: 258/258 exact against the reference, 174/174 W4 layers on the trained grid, Humming on `gate_up_proj`, Marlin on the rest. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave B: conventional W4 with INT4 PLE (W4-4), reference gate, 710 prompts seed 0, serving | 0.34 | $0.94 (1,228 s) | 30 | `artifacts/conv_w4_23/wave_c/eval_w4_int4/`, `logs/23_w4/` (local); job `6b168eff6189de81a1f4092d` | Passed: 258/258 on the trained grid; math 54.7, IFEval 83.8, MMLU-Pro 64.2, BFCL 90.0; 5.676 GiB. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave C: H3-Affine-8 and H3-Affine-4 from the W4 master, reference gate, 710 prompts seed 0, serving | 0.65 | $1.80 (2,351 s) | 30 | `artifacts/conv_w4_23/wave_c/eval_h3/`, `logs/23c/` (local); job `6b168ddb4c44166858b4b147` | Passed as a run. Behavior: MMLU-Pro 57.1 / 58.8 against 67.5 / 64.2 for W4; not a promising candidate without recovery. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave C: U3-8 diagnostic (all 258 linears affine INT3 g=32 from the W4 master), reference gate, 710 prompts seed 0, serving | 0.36 | $0.99 (1,294 s) | 30 | `artifacts/conv_w4_23/wave_c/eval_u3/`, `logs/23c/` (local); job `6b16988e544e98e3afe7a2d9` | Passed as a run. Behavior: math 43.3, MMLU-Pro 56.7; post-hoc uniform W3 of this master is not usable. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA H200 | Wave D: H3-Affine hybrid QAT-SFT smoke 1 (5 steps, pause, resume) | 0.18 | $0.91 (654 s) | 30 | `artifacts/h3_qat_23/smoke_1_failed_resume/` (local); job `6b16a73e544e98e3afe7c571` | Failed at the resume (loader asked the checkpoint's weights for the stock snap); start, gradients, buffers and checkpoint passed. Fixed in `025661e3`. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA H200 | Wave D: H3-Affine hybrid QAT-SFT smoke 2 (5 steps, pause, exact resume, 2 steps, master) | 0.20 | $0.99 (715 s) | 30 | `artifacts/h3_qat_23/smoke/` (local, with the job log); job `6b16ad206189de81a1f44843` | Passed in the job; its last files, the master included, never reached the bucket. Publish confirmation added in `edfaf323`. |
| 2026-12-07 | Hugging Face Jobs | none (`cpu-upgrade`, four jobs) | Wave D: bucket-mount flush tests (7.4 GB with and without fsync), bucket API check and publish-confirmation test on the trainer image | 0.05 | <$0.01 (182 s in all) | 30 | jobs `6b16b16e544e98e3afe7d2e3`, `6b16b1706189de81a1f45131`, `6b16b2506189de81a1f452f0`, `6b16b3626189de81a1f454cf`; test files removed from the bucket | Passed: the mount delivered both large files; the confirmation waited for one file and uploaded the other directly. The smoke's loss was not reproduced. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA H200 | Wave D: H3-Affine hybrid QAT-SFT from the W4 master, 250 steps, screen and gate at the step-125 pause, resume, master staged and confirmed | 0.54 | $2.71 (1,952 s) | 30 | bucket `h3_qat_23/train/decoder_master.safetensors` (7,780,467,752 bytes, sha256 `c109dac1...bc34`), second copy on Volume `edgethink-runs:/masters/h3_qat_23/`; `artifacts/h3_qat_23/train/` (local); job `6b16de0cee3e16bc21af9a34` | Passed: gate `continue`, exact resume, held-out loss 0.3956 to 0.3859, final digest `441ddfb2...7dfe`, 84 affine buffers unchanged, 1,818 other tensors equal to stock. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave D: H3-QAT-4 (trained hybrid, INT4 PLE), packed-digest gate, 710 prompts seed 0, serving | 0.32 | $0.89 (1,165 s) | 30 | `artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int4/`, `logs/23d/` (local); job `6b16e63cee3e16bc21afb51f` | Passed: served decoder equals the trained digest; math 56.7, IFEval 81.9, MMLU-Pro 62.5, BFCL 88.8; 5.508 GiB; `c=32` 2,798 tokens/s. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave D: H3-QAT-8 (trained hybrid, INT8 PLE), packed-digest gate, 710 prompts seed 0, no serving trials | 0.21 | $0.57 (748 s) | 30 | `artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int8/`, `logs/23d/` (local); job `6b16eb9ed4e4160c761b2f32` | Passed: served decoder equals the trained digest; math 61.3, IFEval 83.8, MMLU-Pro 64.6, BFCL 86.9; 6.821 GiB. |
| 2026-12-07 | Modal | none (4 CPU) | Wave D: second copy of the H3-QAT master, bucket to Volume, SHA-256 checked | 0.01 | ~$0.15 (estimate, one 7.78 GB copy; Modal's bill is authoritative) | 30 | Volume `edgethink-runs:/masters/h3_qat_23/decoder_master.safetensors` | Passed: SHA-256 on the Volume equals the training record's. 45.1 s. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave E: H3-QAT-4 and H3-QAT-8 re-packed from the master, digest gate, 710 prompts on seeds 1 and 2 each, no serving trials | 0.56 | $1.54 (2,022 s) | 30 | `artifacts/h3_qat_23/deploy/eval_confirm_h3_qat/`, `logs/23e/` (local); job `6b16f36bd4e4160c761b66b3` | Passed: served decoder equals the trained digest at both widths. Three-seed means: H3-QAT-4 math 56.4, IFEval 83.1, MMLU-Pro 64.6, BFCL 88.8; H3-QAT-8 56.0, 82.5, 64.7, 88.5. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave E: W4-4 (conventional W4, INT4 PLE), 710 prompts on seeds 1 and 2, no serving trials | 0.30 | $0.81 (1,064 s) | 30 | `artifacts/conv_w4_23/wave_c/eval_confirm_w4_int4/`, `logs/23e/` (local); job `6b16f3b2d4e4160c761b67a6` | Passed. Three-seed means: math 55.3, IFEval 83.8, MMLU-Pro 64.3, BFCL 89.0; no difference from H3-QAT-4 detected. |
| 2026-12-07 | Modal | 1 x NVIDIA B200 (+ 4-CPU pack Sandbox) | Section 11 / Task B: H3-QAT-4 packed on the Volume, then the B200 compatibility smoke (`h3qat4_pack1`, `h3qat4_smoke1`, launched from `f33bb259` by the session before this one) | 0.12 | $0.97 billed (app `edgethink-23e-b200-smoke`, 19:00Z hour) | 55 | Volume `edgethink-runs:/checkpoints/packed_23e_h3_qat_ple_int4/`, `edgethink-runs:/b200_smoke_23/h3qat4_smoke1/`; local `artifacts/b200_smoke_23/h3qat4_smoke1/` | Passed: sm_100, Humming on gate/up, Marlin elsewhere, INT4 PLE, finite, file `83f8829e...d0a3`. A second pack attempt (`20261207T192319Z`, 26 s of CPU) refused to overwrite the packed folder, as designed. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Task B: allocation-constrained serving of H3-QAT-4 at 12 and 8 GiB (`memory_demo_23f.py`) | 0.14 | $0.38 (492 s) | 30 | bucket `memory_demo_23f/h3qat4_run1/`, local `artifacts/memory_demo_23f/h3qat4_run1/`; job `6b1709a3d4e4160c761bec43` | Passed. Both budgets served; sampled device peak exceeds each budget by about 0.5 GiB. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Task C: Google `gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa` unchanged, frozen seed-0 710 + warmed c=1/c=32 serving | 0.35 | $0.95 (1,246 s) | 30 | bucket `deploy_22f/google_qat/`, local `artifacts/deploy_22f/google_qat/`, `logs/23f/`; job `6b170a55d4e4160c761bef6a` | Passed. Strict math 38.0, relaxed 58.7, IFEval 81.3, MMLU-Pro 65.4, BFCL 82.5; 11.32 GiB resident. |
| 2026-12-07 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Task D: Wave F Type-I mining pilot, 140 train-split prompts, H3-QAT-4 and stock BF16, one sample each | 0.26 | $0.71 (930 s) | 55 | bucket `wave_f/pilot/mining_seed0/`, local `artifacts/wave_f/pilot/mining_seed0/`, `logs/wave_f/`; job `6b17120aee3e16bc21b0a334` | Passed. Type I 10, Type II 11, eligible corrective targets 4 of 140. |
| 2026-12-08 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave G Phase 1: H3-QAT-4 adaptive rollouts on the 180-question pilot (2+2 attempts, 8-question diagnostic) and upload of the private fallback copy | 0.17 | $0.47 (616 s) | 55 | bucket `wave_g_23/phase1/pilot1/`, local `artifacts/wave_g_23/phase1/pilot1/`, `logs/wave_g/`; repo `johannn05/edgethink-h3-qat-4-fallback` (private); job `6b174b4fee3e16bc21b2a6f8` | Passed. 1,308,128 tokens; student-success yield 132/180; fallback verified. Baseten (not a GPU row): Model APIs $0.1171, Sandbox <= $0.0025. |
| 2026-12-08 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Wave G Phase 1B: Pilot 2 adaptive rollouts (137 questions, 2+2 attempts, 20-question diagnostic) and a native BasetenSandbox smoke | 0.19 | $0.52 (680 s) | 55 | bucket `wave_g_23/phase1b/pilot2/`, local `artifacts/wave_g_23/phase1b/pilot2/`, `logs/wave_g2/`; job `6b176c5dee3e16bc21b3e045` | Passed. 1,695,350 tokens; first-attempt 71/137; accepted after the easy cap 44/137. Baseten (not a GPU row): Model APIs $0.1229 (gold screen), Sandbox about $0.0005. |
| 2026-12-08 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Three-seed confirmation: pre-Wave-D H3-Affine-4, frozen 710 on seeds 1 and 2 | 0.30 | $0.83 (1,088 s) | 30 | bucket `conv_w4_23/wave_c/eval_confirm_h3_affine_int4/`, `logs/23f/`; job `6b1782f4d4e4160c76202273` | Passed; file `4828e06b...b9da`, decoder `1aa88e95...8adb`. |
| 2026-12-08 | Hugging Face Jobs | 1 x NVIDIA RTX PRO 6000 | Three-seed confirmation: Google W4 QAT `@6cd26aaa`, frozen 710 on seeds 1 and 2 | 0.24 | $0.67 (879 s) | 30 | bucket `deploy_22f/google_qat_seeds12/`, `logs/23f/`; job `6b178392d4e4160c762026aa` | Passed; 1,420 of 1,420 answered. |

**Running totals:** 32.32 GPU-hours, ~$140.49 at list GPU prices (55: ~$122.04, 30: ~$18.45, 15: 0), which adds Prompts 18b and 19's GPU rows (4.92 h, $19.76) to 27.40 h and $120.73; CPU rows are not in these sums. **Modal:** about 81,228 H200 seconds at $4.99/h since the start. Modal's billing report gives $109.10 for December up to 2026-12-04 22:58Z, plus **$17.70** on 5 December (the hourly report, read at about 04:40Z; Track A $9.54, Track B $8.16, every app attributed). That is about **$126.80**, leaving about **$73.20 of the $200 of credit**. **Hugging Face Jobs:** 1,690 H200 seconds at $5.00/h (about $2.35) and 32,984 RTX PRO 6000 seconds at $2.75/h (about $25.20), about $27.55 in all, by the jobs' own records. The platforms' bills are authoritative.

Rows dated 2026-12-05 `#21B2` and later are not in the running totals above. Prompts 20a to `#21C3` have no ledger rows: their GPU jobs and billed spend are in their entries below.

## Provenance of Steps 1-9

Steps 1 to 9 were executed in the prework repository `where-the-bits-go` and are reproduced unchanged from its
commit `5968881`. Paths and commit hashes in those entries refer to that repository: `configs/*.yaml` there is
`configs/edgethink/*.yaml` here, `tests/test_*.py` there is `tests/edgethink/test_*.py` here, and "Halo `99d71e5`"
is the Halo commit that repository was checked against, not this checkout's base (`e4048dd7`, Halo 1.3.0).
Entries from "Gate 1-2 bring-up" on were executed in this repository.

## Step 1 — Repository scaffold, reference W3/W4 STE quantizer, CPU verification tests

- **Timestamp:** 2026-11-26T00:51:06Z
- **Commit:** run on top of `86cdb72` (tag `preregistration-v3.1`); this entry is committed together with the Step 1 changes.
- **Environment:** Windows 11, Python 3.12.10, torch 2.5.1+cpu, pytest 9.1.1 (CPU only).

**Files changed**

- `pyproject.toml`
- `quantization/__init__.py`, `quantization/ste.py`
- `objectives/__init__.py`, `integrations/__init__.py`, `integrations/halo/__init__.py`, `evaluation/__init__.py`, `data/__init__.py`
- `experiments/.gitkeep`
- `tests/test_quantization.py`
- `docs/RUN_LOG.md`

**Command**

```
python -m pytest tests/test_quantization.py -v 2>&1 | tee logs/latest.log
```

**Result:** 38 passed, 0 failed, 0 skipped in 13.83 s (exit code 0).

| Gate item | Test | Cases |
|---|---|---|
| #1 zero-block finiteness | `test_zero_block_finiteness` | 8 (W3/W4 x g=128/64 x bf16/fp32) |
| #2 exact grid membership + `Shard(0)` row parity | `test_exact_grid_membership_and_row_sharding` | 8 |
| #3 analytical identity STE | `test_analytical_identity_ste_backward`, `..._through_linear` | 8 + 4 |
| #10 export idempotence | `test_export_idempotence` | 1 |
| telemetry | `test_dynamic_grid_telemetry_pure_scale_shift` | 4 |
| BPW + manifest | `test_effective_bpw_and_module_manifest` | 1 |
| supporting | protocol-constant check, unsupported-grid rejection, round-half-to-even | 1 + 1 + 2 |

**Key numbers**

- Decoder-linear effective BPW: W3 g=128 = 3.125, W4 g=128 = 4.125 (W3 g=64 = 3.25, W4 g=64 = 4.25).
- Checkpoint formats, decoder-linear BPW at g=128: `master_shadow_bf16` 16.0, `snapped_w3_grid_bf16` 16.0, `packed_w3` 3.125, `w4_container_w3_codes` 4.125.
- Pure scale shift (W3, g=128, 8x512 bf16 weight):
  - `W -> 2.0 * W`: code_flip_rate 0.0, scale_change_rate 1.0, rel_dequant_frobenius_change 1.0 (analytical |c - 1| = 1.0).
  - `W -> 0.5 * W`: code_flip_rate 0.0, scale_change_rate 1.0, rel_dequant_frobenius_change 0.5.
- Ordinary noisy update (sigma = 0.05, same weight): code_flip_rate 0.0486, scale_change_rate 0.8125, rel_dequant_frobenius_change 0.2006.
- Toy manifest: 14 quantized decoder linears (2 blocks x 7 projections), tied `embed_tokens`/`lm_head` detected and counted once, 0 violations.

**Warnings, edge cases, open blockers**

- No pytest warnings.
- Codes are computed as `round(w_fp32 / s)` with `s` the stored bf16 scale upcast to fp32, so codes always agree with the scale that is saved. Rounding the scale to bf16 can push `|w| / s` marginally past `q_max`; the clip absorbs it and the absmax element of every non-zero group still maps to `+-q_max` (asserted).
- For bf16 master weights the fake-quant forward is bit-identical to the snapped bf16 weight. For fp32 masters the fake-quant product is formed in fp32 (exact), while the snapped checkpoint is always bf16; the two then differ by bf16 rounding of `q * s`. All protocol runs use bf16 masters.
- Re-quantizing a snapped bf16 weight is not guaranteed to reproduce the same codes/scales, which is why snapped checkpoints store codes, scales and the snapped weight and are reloaded verbatim (`SnappedLinear`); the test fails if the quantizer is invoked during reload or forward.
- `rel_dequant_frobenius_change` returns `inf` when the previous quantized weight is all-zero and the current one is not (0.0 when both are zero).
- `group_size` is restricted to {128, 64} and `bits` to {3, 4}; anything else raises.
- Manifest classification is name-based. It has only been exercised on a toy model; the real `google/gemma-4-E4B-it` attribute names (per-layer embeddings, tower prefixes) must be checked against a live manifest before wrapping. Any module that is not an explicit target is frozen regardless of name.
- Gate items #4-#9 (FSDP2 multi-GPU parity, native Gemma forward parity, sampler contract, loss masking, sync/KV invalidation, resume) are not covered by this step.
- No blockers.

## Step 2 — Chunked pre-LM-head path, OPD / EOPD / QAD objectives, gate tests #5-#7

- **Timestamp:** 2026-11-26T01:08:16Z
- **Commit:** run on top of `50b8566`; this entry is committed together with the Step 2 changes.
- **Environment:** Windows 11, Python 3.12.10, torch 2.5.1+cpu, pytest 9.1.1 (CPU only).

**Files changed**

- `objectives/opd.py`, `objectives/eopd.py`, `objectives/chunked_lm.py`, `objectives/__init__.py`
- `tests/test_objectives.py`, `tests/conftest.py`
- `docs/RUN_LOG.md`

**Command**

```
python -m pytest tests/test_quantization.py tests/test_objectives.py -v 2>&1 | tee logs/latest.log
```

**Result:** 47 passed, 0 failed, 0 skipped in 16.37 s (exit code 0, zero warnings). 38 quantization tests (unchanged) + 9 objective tests.

| Gate item | Test | Cases |
|---|---|---|
| #5 native forward + chunked gradient parity | `test_chunked_native_gemma_parity_with_softcap_saturation` | 2 regimes x {OPD, EOPD, QAD} x chunk sizes {1, 7, 16, 256} |
| #6 frozen teacher + sampler contract | `test_frozen_teacher_and_sampler_distribution_contract` | 1 |
| #7 exact loss masking | `test_exact_loss_masking` | 1 |
| invariants | `test_opd_unclipped_ratio_in_surrogate`, `test_eopd_teacher_only_topk_renormalization`, `test_tau_calibration_qad_coverage_gate_and_grad_diagnostics`, `test_protocol_constants_match_yaml`, `test_softcap_transformation_and_projection` | 5 |

**Key numbers — gate #5 (toy 2-layer Gemma-style LM, W3 g=64 STE projections, float32, batch 3 x seq 23, V=96; worst case over chunk sizes 1/7/16/256)**

Chunked pre-LM-head path vs. unmodified native full-logit forward. Loss and gradient differences are relative (gradient: max abs entry difference / max abs gradient entry). Step differences are after one AdamW step (lr 2e-5, betas (0.9, 0.95), eps 1e-8, wd 0.01) in units of lr.

| Regime | Objective | rel loss diff | rel grad diff | step diff / lr, entries with abs(g) >= 1e3 eps | step diff / lr, all entries | rel loss error with soft-cap omitted |
|---|---|---|---|---|---|---|
| cap = 0.5 (mean abs(z/cap) = 2.55) | OPD | 0.0 | 4.4e-07 | 3.7e-04 | 3.4e-03 | 1.15 |
| cap = 0.5 | EOPD | 0.0 | 2.7e-07 | 1.9e-04 | 1.8e-02 | 0.134 |
| cap = 0.5 | QAD | 1.3e-07 | 3.3e-07 | 3.7e-04 | 6.3e-03 | 5.82 |
| cap = 30, scaled logits (mean abs(z) ~ 40, abs(z/cap) = 1.34) | OPD | 8.5e-07 | 8.8e-06 | 1.9e-04 | 2.5e-02 | 1.39 |
| cap = 30, scaled | EOPD | 1.3e-06 | 8.8e-06 | 1.9e-04 | 2.9e-02 | 1.3e+03 |
| cap = 30, scaled | QAD | 1.9e-05 | 2.2e-05 | 3.7e-04 | 4.1e-02 | 5.6e+05 |

- Asserted tolerances: loss rel 1e-5 (abs floor 1e-7), gradient rel 1e-4, step 1e-3 lr on well-conditioned entries, plus the per-entry analytical bound below.
- Teacher scoring (`score_teacher_chunked` vs. native): max abs target log-prob difference 0.0 in both regimes; entropy, top-16 / top-64 log-probs, indices and retained mass all match.
- Both PPO clipping branches and the interior are exercised (importance ratios span 0.53-1.88 and 0.57-4.15).

**Key numbers — gate #6**

- Teacher parameters: `grad is None` and bit-identical after a full OPD and a full EOPD forward/backward/AdamW step.
- Untruncated sampler, V=16, N=50,000, seed 1234: max abs frequency error 1.64e-03 (limit 0.01); chi-square 7.95 on 15 d.o.f. (critical 37.70 at p=0.001).
- Negative controls: chi-square 6.47e+04 with `top_k=4`, 2.00e+03 with `top_p=0.95`.

**Key numbers — gate #7**

- Max change in loss or any parameter gradient under perturbation of hidden states, target ids, advantages, behavior log-probs, teacher entropies and teacher top-k tensors on prompt / padding / post-EOS positions (including NaN and inf garbage): exactly 0.0 for OPD, EOPD and QAD, chunked and full-logit paths.
- All-zero mask: loss exactly 0.0, all gradients exactly zero and finite.

**Warnings, edge cases, open blockers**

- **Gate #5 must be re-verified on real `google/gemma-4-E4B-it` weights on GPU** (bf16, V=262,144, chunk 256-512) on Day 1 of GPU access. The CPU test only establishes parity on a toy model in float32.
- One-step AdamW parity is not uniform across entries. The first Adam update is `-lr * g / (abs(g) + eps)`, so a float32 gradient mismatch `dg` is amplified by up to `lr / eps` where `abs(g)` is comparable to `eps`. The test asserts the exact per-entry bound `abs(dw) <= lr * abs(dg) / eps + rounding` everywhere and `1e-3 * lr` on entries with `abs(g) >= 1e3 * eps`; the all-entry maximum (up to 4.1e-02 lr) is reported above and comes from near-zero gradient entries only.
- In the cap=30 scaled-logit regime the toy QAD loss is small in absolute terms (about 4e-4, gradient scale 2e-4), because the scaled tied embedding dominates the residual stream and the quantized student stays close to the teacher. Its relative loss difference (1.9e-05) is inside the absolute floor (abs diff 8e-09); gradient parity there is 2.2e-05 relative.
- Losses select active rows before the LM head rather than multiplying by the mask, so inactive positions never enter the graph. Chunks with no active token are skipped.
- `build_completion_mask` returns a boolean mask and rejects `pad_token_id == eos_token_id` (a truncated rollout would be indistinguishable from a finished one). The first pad token inside a completion also terminates it. Without a pad id, padding after a missing `<eos>` cannot be recognised.
- `mean_topk_mass_high_entropy` is `nan` when no active token passes the entropy gate; `grad_norm_ratio` / `grad_cosine_similarity` are `inf` / `nan` where undefined.
- `calibrate_tau` and the coverage gate use linear interpolation between order statistics (matches `torch.quantile`), computed in float64. The coverage gate picks the top-15% entropy tokens by count (`ceil`), ties resolved by position.
- `validate_training_sampling_config` is strict: `top_k` must be exactly `-1` and `logit_bias` exactly `None`. Rollout engines that encode "disabled" differently (for example `top_k=0`) need an explicit mapping in the integration layer.
- The gate #6 sampler check covers the reference sampler only. Matching the actual rollout engine's sampling distribution to the PPO denominator is part of gate #8 / the four-path policy audit.
- Gate items #4, #8, #9 remain open. No blockers.

## Step 3 — AdamWBF16 stochastic rounding, checkpoint resume / fork, four-path policy audit (gates #8, #9)

- **Timestamp:** 2026-11-26T01:29:21Z
- **Commit:** run on top of `eea317d`; this entry is committed together with the Step 3 changes.
- **Environment:** Windows 11, Python 3.12.10, torch 2.5.1+cpu, pytest 9.1.1 (CPU only).

**Files changed**

- `quantization/optim.py`, `quantization/checkpoint.py`, `quantization/__init__.py`
- `integrations/policy_audit.py`, `integrations/__init__.py`
- `tests/test_systems_gates.py`
- `docs/RUN_LOG.md`

**Command**

```
python -m pytest tests/test_quantization.py tests/test_objectives.py tests/test_systems_gates.py -v 2>&1 | tee logs/latest.log
```

**Result:** 52 passed, 0 failed, 0 skipped in 22.26 s (exit code 0, zero warnings). 38 quantization + 9 objective tests (unchanged) + 5 systems tests.

| Gate item | Test |
|---|---|
| #8 sync, version, KV-cache invalidation | `test_four_path_policy_consistency_and_kv_cache_invalidation` |
| #9 update and checkpoint resume | `test_update_and_deterministic_checkpoint_resume` |
| fork rule (section 4.1) | `test_warm_start_fork_preserves_masters_and_resets_optimizer` |
| optimizer | `test_adamw_bf16_stochastic_rounding_unbiased_and_small_steps`, `test_adamw_bf16_defaults_schedule_and_float32_equivalence` |

All systems tests run a bf16 toy 2-layer Gemma-style LM (14 W3 g=64 `STEQuantizedLinear` projections, V=96, soft-cap 0.5) trained with `AdamWBF16` on `chunked_eopd_loss`. The toy learning rate is 1e-3 (far above the pilot range) so a few steps visibly move bf16 weights and W3 codes.

**Key numbers — stochastic rounding**

- Bias over 20,000 draws for 10 values of both signs spanning 1.7e-30 to 6.0e23: max abs bias 9.3e-03 BF16 ULP, against a 5-sigma bound of 1.77e-02 ULP. Round-to-nearest on the same values is biased by more than 0.2 ULP.
- `+0.0`, `-0.0`, `+inf`, `-inf`, `nan` and exactly representable values are returned unchanged; `+-float32 max` rounds to `+-bfloat16 max`, never `inf`.
- Small steps on a bf16 weight at 1.0 (16,384 elements, 200 steps, lr 1e-5, constant gradient): round-to-nearest write-back drift 0.0 (stuck); `AdamWBF16` mean drift -2.014e-03 against an expected -2.000e-03 (`-steps * lr`).
- On float32 parameters `AdamWBF16` matches `torch.optim.AdamW` over 25 steps (rtol 1e-6).

**Key numbers — gate #9**

- Step 1: all 14 master weights move; mean over layers: code_flip_rate 1.27e-02, scale_change_rate 0.725, rel_dequant_frobenius_change 6.23e-02.
- 5-step continuous run vs. resume from the step-2 checkpoint into a new model, new optimizer and new scheduler: max abs master-weight difference at step 5 = 0.0 (`torch.equal` on every master weight, every codes / bf16 scales / snapped tensor, `exp_avg`, `exp_avg_sq`, step count, LR, rounding-generator state and global RNG state). Step-5 loss 0.6845280 in both runs.
- Skipping the optimizer state or the RNG state on resume breaks parity (asserted).

**Key numbers — gate #8**

- Clean synchronous cycle (`probe v0 -> loss -> step -> snap -> disk reload sync v1 + reset_prefix_cache() -> audit`): all four paths pass; version 1; codes and scales exact on 14 layers; path-2 log-prob MAE 0.0, `d_n` 0.0, full-vocab KL 0.0, top-16 overlap 1.0; staleness 0; path 3 sees the probe move by 4.15e-02 nats (MAE, v0 to v1) and match the v1 trainer reference exactly.
- Stale prefix cache (sync v2 with `reset_cache=False`): path 3 fails with log-prob MAE 3.78e-02 and full-vocab KL 3.74e-03 against the v2 trainer reference; paths 1, 2 and 4 still pass. After `reset_prefix_cache()`: MAE 0.0, KL 0.0, path 3 passes.
- Stale version (trainer 3, engine 2): path 4 fails with staleness 1.
- Tampered int8 code, tampered bf16 scale, corrupted snapped weight with intact codes/scales, and wrong expected version: path 2 fails in each case.
- Tolerance: with `d_ref = 0`, `MismatchTolerance(abs_tol=1e-4, rel_tol=0.5)` accepts 1e-5 logit noise (MAE 8.2e-06) and rejects 5e-2 noise (MAE 4.1e-02); a bare `2 * D_initial` rule rejects the former and, at `D_initial = 0.2`, accepts a 0.3 drift.

**Warnings, edge cases, open blockers**

- **Remaining for GPU Day 1:** gate #4 (multi-GPU FSDP2 `Shard(0)` parity), gate #5 on real `google/gemma-4-E4B-it` weights, and gate #8 against the live vLLM engine with NCCL / SHM weight sync. The CPU gate #8 test exercises the audit logic against `StatefulPrefixCacheEngine` only; exact zeros (MAE, KL) hold there because trainer and engine run identical CPU kernels, and will not hold across engines. `MismatchTolerance`, `d_ref` and `min_topk_overlap` must be calibrated on repeated fixed probes on hardware; the audit functions take the tolerance as a required argument.
- `torch.optim.Optimizer.load_state_dict` casts state tensors to the parameter dtype, which would truncate float32 Adam moments to bf16 on resume. `AdamWBF16.load_state_dict` restores the moments from the saved state at float32; the resume test asserts the dtype and bit-exact parity.
- Stochastic rounding is unbiased except at the top of the finite range, where a value that would round up past `bfloat16` max is truncated instead of overflowing.
- The rounding generator lives on the CPU and its state is part of the optimizer state dict; `load_state_dict` refuses a state without it. One generator is shared by all parameters, so bit-exact resume also requires the same parameter order.
- `AdamWBF16(seed=None)` seeds the rounding generator with 0. Arms that must differ in rounding noise need an explicit seed.
- LR schedule convention: multiplier `(s + 1) / warmup_steps` during warmup (first step at non-zero LR, warmup ends at 1.0), then half cosine to `min_lr_ratio` at `total_steps`; `warmup_steps` defaults to `round(0.05 * total_steps)`.
- Training checkpoints save the torch CPU and CUDA RNG states only. Python `random` and NumPy RNG states are not saved; data order must come from torch RNG or be derived from the step counter.
- `save_training_checkpoint` / `load_training_checkpoint` / `fork_from_warm_start` refuse a model whose quantized layers do not match the checkpoint `bits` / `group_size`. They do not check that master weights are bf16.
- `fork_from_warm_start` does not restore RNG state and keeps the parent `version_id`; it rejects a factory that returns a used optimizer or a scheduler not at step 0.
- Path 3 needs a weight update, so it is run around the sync (`verify_kv_cache_invalidation`) and its report passed to `run_four_path_policy_audit`; an audit without it does not pass. If an update leaves the probe log-probs unchanged, path 3 reports failure (it cannot tell a no-op update from a stale cache).
- Path 2 scores the probe with the prefix cache bypassed, so it isolates weight and numerical agreement from cache leakage.
- `StatefulPrefixCacheEngine` caches per-sequence hidden states and reuses the longest cached sequence that is a prefix of the query. It is a correctness reference, not a KV-cache performance model.
- The toy model in `tests/test_systems_gates.py` duplicates the one in `tests/test_objectives.py` (bf16 here, float32 there); the Step 2 test file was left untouched.
- No blockers.

## Step 4 — Evaluation parsing, paired bootstrap statistics, hesitation penalty, dataset deduplication

- **Timestamp:** 2026-11-26T01:49:29Z
- **Commit:** run on top of `9be24f6`; this entry is committed together with the Step 4 changes.
- **Environment:** Windows 11, Python 3.12.10, torch 2.5.1+cpu, pytest 9.1.1 (CPU only).

**Files changed**

- `evaluation/parsing.py`, `evaluation/stats.py`, `evaluation/lotfi_penalty.py`, `evaluation/__init__.py`
- `data/dedup.py`, `data/__init__.py`
- `tests/test_evaluation_and_data.py`
- `docs/RUN_LOG.md`

**Command**

```
python -m pytest tests/ -v 2>&1 | tee logs/latest.log
```

**Result:** 58 passed, 0 failed, 0 skipped in 23.72 s (exit code 0, zero warnings). 38 quantization + 9 objective + 5 systems tests (unchanged) + 6 evaluation / data tests.

| Area | Test |
|---|---|
| constants vs. `protocol.yaml` / `pilot.yaml` | `test_evaluation_and_data_constants_match_yaml` |
| thinking format, boxed answers, 8-gram loops, warm-start gate | `test_parsing_boxed_repetition_and_warm_start_gate` |
| Pass@k, cost per correct, paired bootstrap, six outcomes | `test_pass_at_k_cost_and_six_outcome_bootstrap` |
| H1b schema and pre-onset windows | `test_h1b_pre_onset_windows_and_schema` |
| hesitation penalty, phrase probability | `test_lotfi_penalty_calibration_and_phrase_mass` |
| deduplication | `test_dataset_deduplication_and_report` |

**Key numbers — six-outcome rule on synthetic arms (paired bootstrap, 10,000 resamples, n=8, seed 0)**

| Outcome | Problems | Delta 95% CI (pp) | R upper bound | Construction |
|---|---|---|---|---|
| `positive_joint_effect` | 400 | [16.25, 24.00] | 0.761 | EOPD solves more problems at equal tokens |
| `negative_accuracy_effect` | 400 | [-24.00, -16.25] | 1.636 | arms swapped |
| `mixed_trade_off` | 400 | [16.25, 24.00] | 2.284 | EOPD solves more at 3x tokens |
| `practical_equivalence` | 400 | [-1.00, 1.00] | 1.027 | near-identical arms, two problems flipped each way |
| `inconclusive` | 60 | [0.00, 11.67] | 1.000 | small sample; lower bound is 0, not above it |
| `training_engineering_failure` | 400 | [16.25, 24.00] | 0.761 | failure flag overrides a positive CI |

- Precedence checks on the rule itself: a CI of [0.5, 1.5] pp with R upper 1.05 is `positive_joint_effect`, not equivalence; [-1.5, -0.5] pp is `negative_accuracy_effect`; [-2, +2] pp with R upper exactly 1.10 is `practical_equivalence`; R upper 1.1001 turns equivalence into `inconclusive` and positive into `mixed_trade_off`.
- Pairing: with shared per-problem difficulty (300 problems) the paired Delta CI is 9.00 pp wide against 15.33 pp for an unpaired bootstrap of the same data.
- Pass@k: `(n=8, k=8)` is the indicator of at least one correct; `(8, c, 1) = c / 8`; `(8, 1, 4) = 0.5`, `(8, 2, 4) = 1 - 15/70`; `n < k` raises.

**Key numbers — deduplication fixture (12 candidates vs. MATH-500 and AIME-2024-2026)**

| Matched against | exact | normalized | fuzzy 13-gram | total |
|---|---|---|---|---|
| MATH-500 | 1 | 2 | 0 | 3 |
| AIME-2024-2026 | 1 | 1 | 1 | 3 |
| internal duplicates | 1 | 1 | 1 | 3 |

- 3 of 12 candidates kept. Train / dev disjointness: 40-prompt pool, 10 selected as `dev_math`, the remaining 30 as `train_math` with all 10 dev prompts removed as exact matches; a reworded dev prompt is caught by the 13-gram rule.

**Other checks**

- Warm-start gate: pass case; each of the four criteria failing alone; `repetition == 0.40` fails the strict `< 0.40`; inclusive boundaries (0.90, 0.85, accuracy floor) pass; `continue` at 2.5 / 5.0 / 7.5% and `cap_reached_unmet` at 10%.
- Loop onset: 20 unique tokens followed by a period-10 loop gives `loop_start_token_idx = 30`.
- H1b: positive window `[136, 200)` for onset 200; negatives are drawn only from trajectories with no failure before position 264; records contain no length field and are unchanged when trajectories are extended.
- Phrase probability: `p(a, b | c) = 0.30 * 0.60 = 0.18` against a single-token proxy of 0.30.

**Warnings, edge cases, open blockers**

- **Hesitation marker list.** `DEFAULT_HESITATION_MARKERS` is a project-defined list of 50 phrases. It has not been checked against the 50 markers published by Lotfi et al. (arXiv:2606.00206). Replace or verify it against the paper before calibrating baseline (1d), and record the final Gemma-tokenized ids.
- **Gemma 4 token strings.** `parse_gemma4_thinking` uses the markers given in the protocol (`<|channel>thought\n`, `<channel|>`). The trailing tokens stripped from the answer (`<turn|>`, `<end_of_turn>`, `<eos>`, `<pad>`) are an assumption and must be confirmed against the real tokenizer on Day 1; they are a function argument.
- **Repetition rate definition.** `evaluate_warm_start_gate` takes `repetition_8gram_rate` as an input. Whether that is the share of dev completions with a repeated 8-gram or the mean `repeated_ngram_ratio` is not fixed by the protocol; `detect_ngram_repetition` reports both ingredients. The choice must be written into `configs/locked_run.yaml` before the warm-start.
- **Failure onset for abandonment.** `extract_pre_onset_windows` takes the onset index per trajectory from the caller. The schema records `loop_start_token_idx` and `first_correct_token_idx`; which position counts as the onset of an abandonment is an annotation decision that is not made here.
- Cost ratio edge cases: a resample where only EOPD has no correct answer gives `R = inf`; only OPD, `R = 0`; both, `R` is undefined and is counted and treated as `+inf` for percentiles. A `nan` ratio bound classifies as `inconclusive`.
- Bootstrap intervals are percentile intervals with linear interpolation. With `n = k = 8` the per-problem Pass@8 is 0 or 1, so Delta bounds fall on multiples of `1 / problems`.
- Answer matching is string normalization plus exact rational arithmetic, not symbolic equivalence (`x+1` and `1+x` differ). Commas are removed only when the whole answer is a comma-grouped number, so tuples are preserved.
- Deduplication is lexical. Paraphrased or translated copies of sealed problems are not detected, which is what the disclosure string states. Prompts shorter than 13 words match only on identical normalized text.
- The hesitation bias targets marker first tokens, which also begin unrelated continuations (for example the first token of "let me reconsider"). `encode_fn` must not add BOS, and leading-space / capitalization variants are the caller's choice of marker strings.
- `select_lotfi_bias_on_dev` rejects any bias outside the pilot grid.

**Pre-GPU readiness**

- CPU gates complete: #1, #2, #3, #10 (Step 1); #5 toy, #6, #7 (Step 2); #8 reference engine, #9 (Step 3). Evaluation, statistics and data hygiene are implemented and tested (Step 4).
- Remaining, all requiring GPU access on Day 1: gate #4 (multi-GPU FSDP2 `Shard(0)` parity), gate #5 on real `google/gemma-4-E4B-it` weights, gate #8 against the live vLLM engine with NCCL / SHM sync and calibrated tolerances.
- Not yet built: model loading and wrapping, the Halo / vLLM integration, the QAD teacher cache writer, and the training and evaluation drivers. `configs/locked_run.yaml` is still to be frozen after Day-1 profiling.
- No blockers for CPU work.


## Step 5 — Meta-device wrapping, per-device AdamWBF16 rounding generators, multi-stop-token masks, sharded teacher cache, evaluation helpers

- **Timestamp:** 2026-11-28T20:43:52Z
- **Commit:** run on top of `8377b45`; this entry is committed together with the Step 5 changes.
- **Environment:** Windows 11, Python 3.12.10, torch 2.5.1+cpu, numpy 2.1.3, safetensors 0.8.0, sympy 1.13.1, pytest 9.1.1 (CPU only). `math_verify` is not installed.
- `configs/protocol.yaml`, `configs/pilot.yaml` and `docs/preregistration.md` are unchanged against tag `preregistration-v3.1`.

**Files changed**

- `quantization/ste.py` (manifest storage key, `allowed_target_prefixes`), `quantization/wrap.py` (new), `quantization/optim.py`, `quantization/__init__.py`
- `objectives/chunked_lm.py` (`build_completion_mask`)
- `data/teacher_cache.py` (new), `data/__init__.py`
- `evaluation/parsing.py`, `evaluation/__init__.py`
- `tests/test_pre_gpu_prep.py` (new), `tests/test_evaluation_and_data.py` (one assertion, see below)
- `pyproject.toml` (`numpy` dependency; `safetensors` and `sympy` as optional extras)
- `docs/RUN_LOG.md`

**Command**

```
python -m pytest tests/ -v 2>&1 | tee logs/latest.log
```

**Result:** 67 passed, 0 failed, 0 skipped in 32.04 s (exit code 0, zero warnings). 58 earlier tests + 9 new tests in `tests/test_pre_gpu_prep.py`.

| Area | Test |
|---|---|
| meta-device manifest and wrapping | `test_meta_device_manifest_and_decoder_wrapping` |
| per-device rounding generators, resume | `test_adamw_bf16_per_device_generator_state_and_resume` |
| several stop tokens in the completion mask | `test_build_completion_mask_with_multiple_stop_tokens` |
| teacher cache round trip, checksums, coverage gate | `test_teacher_cache_round_trip_checksums_and_coverage_gate[safetensors]`, `[npy]` |
| teacher cache input validation | `test_teacher_cache_writer_validation` |
| repetition rate definition | `test_repetition_8gram_rate_definition` |
| automatic abandonment label | `test_auto_abandonment_v1_labels` |
| symbolic answer matching | `test_answers_match_symbolic_equivalence` |

**Key numbers**

- Manifest on the `meta` device: all parameters report data pointer 0; exactly one tied group is found (`language_model.embed_tokens.weight`, `lm_head.weight`); the manifest is identical to the one built from the same model with real weights. 14 decoder linears wrapped; a connector `q_proj` outside `language_model` is left alone (15 targets without the prefix restriction).
- Optimizer resume: 3 + 3 steps on a `[64, 128]` BF16 parameter are bit-identical to 6 continuous steps after a `torch.save` / `torch.load(weights_only=True)` round trip; restoring a different generator state breaks parity.
- Teacher cache (7 traces, 3 shards, top-64, vocabulary 300), both storage backends: max |float16 - float32| top-k log-prob 7.75e-03; coverage gate p10 mass 0.9992 on a peaked teacher (pass) and 0.3673 on a flat teacher (fail, fallback top-128).
- Active math grader backend on this machine: `sympy`.

**Definitions fixed in this step**

- `repetition_8gram_rate` is the fraction of completions with at least one repeated 8-gram (`has_repetition_loop`). `mean_repeated_ngram_ratio` is logged as a secondary diagnostic. This closes the open item from Step 4. The rate must be computed on token ids of the completion; whitespace words give a different value.
- `detect_auto_abandonment_v1` is the automatic Stage 1 label, tagged `label_source = "auto_abandonment_v1"`. Candidates come from the thought channel only: every closed `\boxed{...}`, the text after `answer is` / `result is`, and the right-hand side of each clause in sentences opened by `therefore` / `thus` / `hence`. `answer_abandoned` is true when a candidate matches the gold answer and the final boxed answer is missing or wrong.
- `answers_match` keeps string and rational normalization as the first stage. Two different rationals never reach the symbolic stage. Otherwise the symbolic backend decides and fails closed.

**Change to an existing test**

- `tests/test_evaluation_and_data.py` asserted that `x+1` and `1+x` do not match. With the symbolic stage they now do. The assertion was changed to `answers_match("x+1", "1+x", symbolic=False)`, which checks the unchanged first stage.

**Warnings, edge cases, open blockers**

- **Grader backend is part of the evaluation definition.** `math_verify` takes precedence over `sympy` when installed, and the two accept different answer sets. The `math_verify` path is written against its documented `parse` / `verify` interface and has not been executed here. Pin one backend in `configs/locked_run.yaml`, install the same one on every machine, and store `active_math_grader_backend()` with each result file.
- **SymPy grader scope.** Answers are translated by a small parser, not by `sympy.parsing.latex.parse_latex` (its ANTLR runtime is not installed and importing it raises a warning) and not by `sympify` on raw text (it evaluates arbitrary input). Supported: numbers, one- and two-letter variable products, `+ - * /`, parentheses, `^`, `\frac`, `\sqrt`, `\pi`, `\infty`, `\cdot`, `\times`, `\div`, and `sin cos tan log ln exp sqrt` with a delimited argument. Unsupported and therefore unmatched unless the strings are equal: tuples, intervals, equations, `\text{...}`, units, degrees, percent signs, Greek letters other than `\pi`, mixed numbers, chained exponents, exponents with more than four digits, answers over 200 characters. `e` is Euler's number and `i` the imaginary unit.
- **Abandonment heuristic limits.** It cannot tell whether a matching value was stated about the quantity asked for, so `correct_intermediate_found` over-counts when the gold answer is a common intermediate value. An unclosed thought with a correct candidate is labelled abandoned and may also be `truncated`. `first_correct_char_idx` is a character offset in the raw completion; converting it to `first_correct_token_idx` needs the tokenizer offset mapping.
- **CUDA generators not exercised.** The per-device generator code runs only its CPU branch here; the CUDA branch of the test is guarded by `torch.cuda.is_available()`. `torch.Generator(device="cuda").get_state()` / `set_state()` and resume parity on GPU must be confirmed on Day 1. A state that names a device missing on the loading machine raises `RuntimeError` and leaves the optimizer untouched.
- **Multi-process seeding.** `derive_device_seed` separates devices within one process. Under FSDP2 every rank sees its own `cuda:0`, so each rank needs a different base seed (for example `seed + rank`); otherwise all ranks draw the same rounding noise.
- **Optimizer state key.** The state now holds `rounding_generator_states` (device name to byte tensor) and `rounding_seed`. A state with the earlier single `rounding_generator_state` key is still accepted and treated as the CPU generator.
- **Manifest storage key.** Materialized parameters are now keyed by storage pointer, offset and shape. Two parameters that view different slices of one storage are no longer reported as tied.
- **Fused-projection audit is global.** A module named like `qkv_proj` or `gate_up_proj` anywhere in the model, including the frozen vision and audio towers, is a violation and blocks `wrap_decoder_linears`. This is unchanged behavior; if the real encoders contain such modules the audit rule needs an explicit decision.
- **Teacher cache.** All `seq_len - 1` prediction positions are stored, prompt positions included, so the arrays stay aligned with `token_ids[1:]`. `top_k` is restricted to 64 or 128. `run_coverage_gate` pools whatever traces it is given; the protocol gate is defined on `dev_math`, so it must be run on a cache built from that split. Shards are opened per call, which keeps Windows file handles short-lived; a training loader may want to keep them open.
- `build_completion_mask` rejects `bool` and non-integer `eos_token_id` values with `TypeError`.

**Pre-GPU readiness**

- Now built: decoder wrapping with a manifest check, the QAD teacher cache reader and writer, both locked micro-definitions.
- Remaining for GPU Day 1: gate #4 (FSDP2 `Shard(0)` parity), gate #5 on real `google/gemma-4-E4B-it` weights, gate #8 against the live vLLM engine, CUDA generator resume, the manifest and wrap run on the real model (first on `meta`), and confirmation of the Gemma 4 stop-token ids and trailing special-token strings.
- Still open from Step 4: the hesitation marker list has not been verified against Lotfi et al.
- Not yet built: model loading, the Halo / vLLM integration, the script that scores the teacher and fills the cache, and the training and evaluation drivers. `configs/locked_run.yaml` is still to be frozen.
- No blockers for CPU work.


## Step 6 — Real Gemma 4 meta-device verification, verbatim hesitation markers, frozen deduplicated splits

- **Timestamp:** 2026-11-28T21:40:34Z
- **Commit:** run on top of `d3f20fe`; this entry is committed together with the Step 6 changes.
- **Environment (tests):** Windows 11, Python 3.12.10, torch 2.5.1+cpu, numpy 2.1.3, tokenizers 0.22.2, pytest 9.1.1 (CPU only).
- **Environment (Gemma 4 manifest build):** a separate virtual environment with torch 2.15.0+cpu and transformers 5.24.1. The installed transformers 4.57.6 has no Gemma 4 classes, and transformers 5.x requires torch >= 2.6.
- `configs/protocol.yaml`, `configs/pilot.yaml` and `docs/preregistration.md` are unchanged against tag `preregistration-v3.1`. No weights were downloaded and no GPU was used.

**Files changed**

- `scripts/build_gemma4_manifests.py`, `scripts/build_hesitation_tokens.py`, `scripts/build_dataset_splits.py` (new)
- `manifests/gemma4_module_manifest.json`, `manifests/gemma4_tokenizer_contract.json`, `manifests/dedup_report.json`, `manifests/dataset_splits_sha256.json` (new)
- `data/gemma4_hesitation_tokens.json` (new)
- `evaluation/lotfi_penalty.py` (verbatim marker list, token map), `evaluation/parsing.py` (trailing special tokens), `evaluation/__init__.py`
- `tests/test_frozen_manifests.py` (new), `tests/test_evaluation_and_data.py` (marker-list assertions)
- `pyproject.toml` (`prep` extra for the build scripts)
- `docs/RUN_LOG.md`

**Commands**

```
python scripts/build_gemma4_manifests.py --revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c   # in the transformers 5.24.1 environment
python scripts/build_hesitation_tokens.py --revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c
python scripts/build_dataset_splits.py
python -m pytest tests/ -v 2>&1 | tee logs/latest.log
```

**Result:** 71 passed, 0 failed, 0 skipped in 30.99 s (exit code 0, zero warnings). 67 earlier tests + 4 new tests in `tests/test_frozen_manifests.py`. The 4 new tests also pass in a copy of the repository without the local source files; in that case the re-encoding and split-checksum blocks are not executed.

**1. `google/gemma-4-E4B-it` on the meta device** (revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, not gated; `config.json`, `generation_config.json`, `tokenizer_config.json`, `tokenizer.json` only)

| Fact | Protocol | Observed |
|---|---|---|
| decoder layers | 42 | 42 |
| hidden size | 2,560 | 2,560 |
| vocabulary | 262,144 | 262,144 |
| `final_logit_softcapping` | 30.0 | 30.0 |
| `attention_k_eq_v` | false | false |
| cross-layer KV-sharing layers | 18 | 18 (layers 24-41) |
| manifest violations | 0 | 0 |
| fused QKV / gate-up projections | 0 | 0 |
| total parameters | ~8.0B | 7,941,100,832 |

- Model class `Gemma4ForConditionalGeneration`; text-decoder target prefix `model.language_model`; layers at `model.language_model.layers.N.{self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj}`.
- **258 linears wrapped, not 294.** The 18 KV-sharing layers have no `k_proj` / `v_proj` modules: `q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` occur 42 times, `k_proj` and `v_proj` 24 times. All wrapped weights have `in_features` divisible by 128 (2,560, 2,048 or 10,240) and no bias.
- Parameters: decoder linears 3,890,216,960 (all trainable after wrapping); text-side frozen 3,578,694,656; vision and audio towers 472,189,216. Packed W3 sizes at g=128: decoder linears 3.125 bpw (1.52 GB), text-only checkpoint 9.29 bpw (8.68 GB), full multimodal 9.69 bpw (9.62 GB). The per-layer embedding table (262,144 x 10,752, 2.82B parameters at BF16) dominates the frozen part.
- Frozen and verified: `lm_head` (tied to `embed_tokens`, one tied group in the manifest), `embed_tokens`, `embed_tokens_per_layer`, all decoder norms, vision tower, audio tower. No trainable parameter outside the 258 master weights.
- Vision and audio projections are `Gemma4ClippableLinear` (not `nn.Linear`) and are additionally outside the prefix.

**Tokenizer contract** (`manifests/gemma4_tokenizer_contract.json`)

- `<pad>` 0, `<eos>` 1, `<bos>` 2, `<|think|>` 98, `<|channel>` 100, `<channel|>` 101, `<|turn>` 105, `<turn|>` 106, `<|tool_response>` 50.
- Stop tokens: `config.json` lists `[1, 106]`; `generation_config.json` lists `[1, 106, 50]`.
- `<|channel>thought\n` encodes to `[100, 45518, 107]`; `<channel|>` to `[101]`. Both strings equal the response template in `tokenizer_config.json` and the parser constants.
- Generation defaults: `do_sample`, temperature 1.0, top-p 0.95, top-k 64, as in section 3.1.
- `<end_of_turn>` and `<start_of_turn>` are not tokens of this tokenizer.

**2. Hesitation markers** (`data/gemma4_hesitation_tokens.json`)

- Source: Lotfi et al., arXiv:2606.00206v1, Appendix C, Table 8, "Overthinking markers (50 tokens)". The list in `evaluation/lotfi_penalty.py` is checked by the build script against the text of the paper's HTML version and matches all 50 entries in order.
- The paper's markers are 50 single tokens, each with a leading space, not phrases. The intervention is `z'(v) = z(v) - lambda` on that set (its equation 1).
- Gemma 4 tokenizer: 49 of 50 leading-space forms are one token. `_recheck` is two tokens (`▁re`, `check`) and is listed under `multi_token_markers`; its first token is not in any penalty set.
- Penalty sets: `verbatim_leading_space` 49 ids (default); `all_variants` 141 ids (plain, leading-space and first-letter case-flipped forms that are one token).

**3. Dataset splits** (`manifests/dedup_report.json`, `manifests/dataset_splits_sha256.json`)

| Source | Hub id | Revision | Rows |
|---|---|---|---|
| MATH-500 | `HuggingFaceH4/MATH-500` | `6e4ed1a2` | 500 |
| AIME 2024 | `HuggingFaceH4/aime_2024` | `2fe88a2f` | 30 |
| AIME 2025 | `MathArena/aime_2025` | `c94da77e` | 30 |
| AIME 2026 | `MathArena/aime_2026` | `d61f4868` | 30 |
| candidates | `agentica-org/DeepScaleR-Preview-Dataset` | `b6ae8c60` | 40,315 |

- 6 candidates with an empty problem or answer dropped; 40,309 shuffled with seed 20261128; 2,730 considered until 2,650 survived.
- Removed 80: MATH-500 7 (0 exact, 1 normalized, 6 fuzzy 13-gram); AIME 2024-2026 8 (0 / 0 / 8); internal duplicates 65 (7 / 3 / 55).
- `dev_math` 150 prompts, JSONL SHA-256 `342d8b310e9fd33ab137732aa4b515795e7f7f950eda2a5ec6dfeff843cf6238`.
- `train_math` 2,500 prompts, JSONL SHA-256 `7b506c12ca82beb628362dd398d8840867948aee6c9a024f3d2984f251e62dc6`.
- Independent re-checks: `dev_math` against the sealed benchmarks, and `train_math` against the sealed benchmarks plus `dev_math`, remove nothing.
- Raw text is not tracked. The manifest holds the candidate row indices of both splits, so the splits can be rebuilt from the pinned candidate file without rerunning the selection.

**4. Halo** (`reference/halo/`, commit `99d71e5`, public; local seam map in `reference/halo/SEAM_MAP.md`, not tracked)

- Seams located for the wrapper, the chunked loss, the snap before sync and the cache reset, with file paths and line numbers; 15 sampled locations were re-read and match.
- Findings that affect the plan are listed under open blockers below.

**Changes to existing behavior**

- `DEFAULT_HESITATION_MARKERS` is replaced by the paper's verbatim list. The earlier project-written phrase list is gone. Two assertions in `tests/test_evaluation_and_data.py` that relied on phrases sharing a first token were rewritten.
- `DEFAULT_TRAILING_SPECIAL_TOKENS` is now `("<turn|>", "<|tool_response>", "<eos>", "<pad>")`: `<end_of_turn>` does not exist in this tokenizer and `<|tool_response>` is a stop token.

**Warnings, edge cases, open blockers**

- **Halo refuses weight sync for dense Gemma 4.** `gemma4` is registered as an MoE family; a checkpoint without routed experts is rejected at trainer construction (`halo/trainers/grpo/rollout/weight_push.py:153-158`). All Halo Gemma 4 recipes use the MoE `gemma-4-26B-A4B-it`. Online OPD on E4B through Halo needs an upstream change, a local patch, or a different rollout path. This is the main risk to the Day-1 plan.
- **Halo has no shared-memory or disk-reload sync and no explicit vLLM `reset_prefix_cache()` call.** Sync is NCCL only; the vLLM cache is cleared by `/pause` before the new weights load, and paused requests resume under the new weights (`mode=keep`).
- **Halo license.** Apache 2.0 with supplemental terms on training-as-a-service revenue. Not a constraint for calling it, but read it before copying code into this repository.
- **Stop-token list for the completion mask.** `[1, 106]` or `[1, 106, 50]` is not yet chosen. The rollout engine stops on all three under the default generation config; the mask and the engine must use the same list.
- **Protocol wording vs. model.** The protocol names seven target projections per layer; 18 layers have five. Effective decoder-linear parameter count and any per-layer telemetry must use the manifest, not `7 x 42`.
- **Component labels in the manifest.** `embed_tokens_per_layer`, the per-layer projections and the `embed_vision` / `embed_audio` projections are frozen under the reason `not_a_target`, not under a named frozen component, because the blocklist names (`per_layer_embeddings`) differ from the real module names. The two multimodal embedder projections (5.9M parameters) are counted as text-side frozen. Freezing is correct; only the labels and that split are affected.
- **Hesitation penalty differs from the paper in three ways.** One marker is not a single Gemma token; the paper's models tokenize differently, so the set is a re-mapping, not the same ids; and Gemma emits the plain form (`Wait`, no leading space) after a newline, which the default 49-id set does not cover. Whether baseline (1d) uses `verbatim_leading_space` or `all_variants` must be fixed before calibration.
- **Candidate pool.** DeepScaleR only; OpenR1-Math was not downloaded. DeepScaleR includes AIME 1984-2023 problems, which is in-distribution for the secondary benchmark by construction, though no 2024-2026 problem survives the matching. No difficulty or format filter was applied beyond dropping empty rows.
- **AIME sources.** Three independently maintained Hub datasets; MathArena's are CC BY-NC-SA 4.0. Their text is not redistributed here.
- **Environment split.** The module manifest was built with transformers 5.24.1 and torch 2.15.0; the test suite runs on torch 2.5.1. The GPU environment needs transformers >= 5.5 and torch >= 2.6, and Halo pins transformers 5.23.0.
- Still not executed: CUDA generator resume, the `math_verify` grader path, and everything that needs weights (gates #4, #5 on real weights, #8 live).


## Step 7 — P1 hardening and pre-registration freeze v3.2

- **Timestamp:** 2026-11-30T21:10:01Z
- **Commits:** code hardening in `2926516` (`fix(p1): ...`), on top of `c5c0c81`. The protocol freeze, the configs, the v3.2 parity tests and this entry are committed together as the next commit (`chore(protocol): freeze pre-registration protocol v3.2 and configs`). The tag `preregistration-v3.2` is left for the author to create.
- **Environment:** Windows 11, Python 3.12.10, torch 2.5.1+cpu, numpy 2.1.3, sympy 1.13.1, safetensors 0.8.0, pytest 9.1.1 (CPU only).

**Command (run after each of the two commits' changes)**

```
python -m pytest tests/ -v 2>&1 | tee logs/latest.log
```

**Results**

| State | Passed | Failed | Skipped | Warnings | Exit |
|---|---|---|---|---|---|
| after code hardening (`2926516`) | 82 | 0 | 0 | 0 | 0 |
| after the v3.2 freeze (this commit) | 90 | 0 | 0 | 0 | 0 |

71 earlier tests + 11 new in the hardening commit + 8 new in `tests/test_protocol_v32.py`.

### Part 1 — code hardening (`2926516`)

**Files changed:** `objectives/eopd.py`, `objectives/chunked_lm.py`, `objectives/__init__.py`, `evaluation/parsing.py`, `evaluation/stats.py`, `evaluation/__init__.py`, `integrations/policy_audit.py`, `integrations/__init__.py`, `quantization/checkpoint.py`, `quantization/__init__.py`, `tests/test_objectives.py`, `tests/test_evaluation_and_data.py`, `tests/test_systems_gates.py`.

| Change | Test |
|---|---|
| empty-gate chunks skip the forward KL; gate entropy means | `test_eopd_gate_entropy_statistics_and_empty_gate_chunks` |
| sampled stop token is supervised | `test_sampled_stop_token_is_supervised` |
| final norm applied exactly once | `test_final_norm_is_applied_exactly_once` |
| parser: repeated channel markers and edge cases | `test_gemma4_parser_edge_cases` |
| H1a concentration, Spearman, binned curve | `test_h1a_localization_statistics` |
| tokens to first success vs. tokens per correct | `test_tokens_to_first_success_is_distinct_from_tokens_per_correct` |
| six outcomes, two positive subtypes, band edges | `test_pass_at_k_cost_and_six_outcome_bootstrap` (extended) |
| weight-grid checksum in path 2 | `test_weight_grid_checksum_detects_any_code_or_scale_change` |
| frozen-teacher checksum | `test_frozen_teacher_checksum_match_and_tamper` |
| request drain in path 4 | `test_synchronous_mode_requires_drained_requests` |
| sampling and stop-token parity | `test_sampling_and_stop_token_parity` |
| Python / NumPy / torch / optimizer RNG resume | `test_checkpoint_restores_python_numpy_torch_and_optimizer_rng` |

**Key numbers**

- Stop-token supervision: on the masking batch, the smallest per-position logit-gradient magnitude at a sampled stop token is 4.47e-02 across OPD, EOPD and QAD; prompt, post-stop and padding positions receive exactly 0. A loss restricted to the three stop-token positions alone gives non-zero gradients on every trainable parameter.
- Final norm: with a non-unit norm scale, post-norm hidden states with `final_norm=None` match the native loss to relative 1e-5; applying the norm again, or omitting it on pre-norm states, changes the loss by more than 1%.
- Six-outcome rule on synthetic arms (paired bootstrap, 10,000 resamples, n = 8, seed 0): seven scenarios cover all six outcomes and both positive subtypes. The new `equivalent_accuracy_efficiency_gain` scenario (near-identical accuracy, 0.7x tokens) classifies as expected. A grid of 9 x 9 x 7 x 7 bound combinations around the thresholds yields exactly one outcome each, and every non-failure outcome occurs.
- RNG resume: after a checkpoint, three further updates interleaved with Python, NumPy and torch draws are identical between the continuous and the resumed run; without the RNG restore both the draws and the weights differ. The saved Python and NumPy states are lists of ints and load under `torch.load(weights_only=True)`.

**Behavior changes to note**

- `eopd_gate_statistics` now returns a six-field named tuple (three fields before). `EOPDLossOutput` gains `mean_entropy_all`, `mean_entropy_gated`, `mean_entropy_ungated`.
- `ParsedCompletion` gains `has_repeated_channel_markers`; a completion with a repeated opener or closer is no longer compliant.
- `classify_joint_ci_outcome` takes an optional `ratio_ci_low`. When it is omitted it is treated as 1.0, which keeps the earlier single-bound behavior; every reporting path must pass the real bound.
- A `Delta` interval inside the +/-2 pp band with `ratio_ci_high < 0.90` is `positive_joint_effect` / `equivalent_accuracy_efficiency_gain`. This rule precedes the negative-accuracy rule, so an interval such as [-1.5, -0.5] pp with a clear efficiency gain is classified as equivalent accuracy, not as a negative effect. Under v3.1 the same interval was `negative_accuracy_effect`.
- `audit_trainer_to_engine` reports `trainer_grid_checksum`, `engine_grid_checksum`, `grid_checksum_match`; `audit_staleness` takes `in_flight_requests` and fails in synchronous mode when it is non-zero.
- Checkpoints store Python `random` and NumPy global RNG state. Checkpoints written before this change still load; the missing entries are left untouched.

### Part 2 — protocol v3.2 freeze (this commit)

**Files changed:** `docs/preregistration.md`, `configs/protocol.yaml`, `configs/pilot.yaml`, `tests/test_protocol_v32.py` (new), `docs/RUN_LOG.md`.

- `docs/preregistration.md` is rewritten as v3.2 Final. Section numbers 3.1-3.4, 4.1-4.3, 5.1-5.3 and 6.1-6.2 keep their subjects; new sections are 3.5 (optimizer, fair tuning, checkpoint selection), 3.6 (decode-time penalty), 4.4 (schedule and Day-1 rebalancing gate), 5.4 (Halo patch) and 8 (framing).
- `configs/protocol.yaml`: `protocol_version: "3.2"`; new `architecture`, `lotfi_penalty`, `behavioral_h1a`, `schedule`, `reserve_priority` blocks; new fields `efficiency_equivalence_ratio_lb: 0.90`, `stop_tokens_generation_config: [1, 106, 50]`, `qad_trace_retention`, `repetition_8gram_rate_definition`, `supervise_sampled_stop_token`, joint outcome names and subtypes.
- `configs/pilot.yaml`: `day1_compute_rebalancing_gate`, `full_step_vram_profile`, per-device rounding and `seed_plus_rank` rule, identical dev-only tuning budget.
- `tests/test_protocol_v32.py` checks every new config value against the code constant, manifest or tokenizer contract it restates, recomputes the compression and power numbers printed in the document, and verifies that every code symbol and repository path cited in the document exists.

**Numbers recomputed by the parity tests**

- 258 wrapped linears = 5 x 42 + 2 x 24; 3,890,216,960 trainable parameters; 16 / 3.125 = 5.12x; text-only 9.29 bpw = 1.72x, 42% smaller; multimodal 9.69 bpw, 9.62 GB.
- Power note: 100 x 1.96 x sqrt(0.20 / 500) = 3.92 pp. The +/-2 pp band is reachable only below about 5.2% discordance.
- Sealed evaluation: 500 x (8 x 5 + 4 x 2 + 2 x 2) = 26,000 completions. Budget: 10.0 + 12.0 + 10.7 + 18.5 + 6.0 = 57.2 GPU-h essential, 42.8 reserve. Core recovery: 2,000 x 1,536 tokens / 1,200 tok/s x 2 GPUs x 2.5 = 3.56 GPU-h per arm, 10.7 for three arms.

**Verified against sources**

- Jin et al. (arXiv:2603.07079), HTML version: Eq. 8 is the clipped reverse-KL loss, Eq. 9 the additive EOPD objective, Eq. 10 the top-k teacher-renormalized forward KL; k = 16 and tau = 0.8 as stated. Algorithm 1 normalizes by the total token count of the mini-batch, matching the global active-token mean.
- Lotfi et al. (arXiv:2606.00206v1): Eq. 1 and Table 8, as in Step 6.

**Specifications written into v3.2 that were not fixed before; confirm before tagging**

- H1a support criterion: the problem-level 95% CI of C15 above 0.15 and of Spearman rho above 0, on both prefix populations.
- H1b: the abandonment anchor is the end of the first correct candidate conclusion; models are logistic regressions with 5 folds split by problem; support criterion is the CI of PR-AUC(model 2) - PR-AUC(model 1) above 0.
- Budget-truncated trajectories are right-censored and excluded as negatives within 64 tokens of their end. `extract_pre_onset_windows` does not enforce this; the caller must drop them.
- QAD teacher traces are sampled under the untruncated training sampling contract, one per `train_math` prompt.
- Engineering failure includes a `dev_math` drop of more than 10 pp below the warm-start; one rerun from the warm-start is allowed after a documented fix.
- Minimum useful training exposure is 1,000 prompts per arm, with the fallback order of section 4.4.
- Strategy diversity is computed on problems with at least 2 correct samples in both arms, on exactly 2 correct samples per arm.
- Sealed completions are generated once per arm after the Day-6 freeze.

**Warnings, edge cases, open blockers**

- The "Base Labs self-distillation" reference in section 8 is described in general terms only. No citation was available to check, and none is given.
- The submission time (Dec 10, 9:00 AM PST) is as supplied and is to be confirmed against the Track Rules on Day 1.
- The Halo patch of section 5.4 is specified, not implemented. The four seams were located in Step 6; none of the four changes has been written or run.
- `frozen_components` still lists `per_layer_embeddings`, while the real module is `embed_tokens_per_layer`. The table is frozen either way; only the manifest label differs.
- Still not executed anywhere: CUDA rounding-generator resume, the `math_verify` grader path, gates #4, #5 on real weights and #8 against the live engine.
- No sealed benchmark completion has been generated.


## Step 8 — Pre-tag fix: outcome precedence and H1b censoring

- **Timestamp:** 2026-11-30T21:20:56Z
- **Commit:** on top of `1b52860`; this entry is committed together with the fix. The tag `preregistration-v3.2` has not been created and belongs on this commit, not on `1b52860`.
- **Environment:** Windows 11, Python 3.12.10, torch 2.5.1+cpu, pytest 9.1.1 (CPU only).

**Files changed:** `evaluation/stats.py`, `docs/preregistration.md`, `tests/test_evaluation_and_data.py`, `docs/RUN_LOG.md`.

**Command**

```
python -m pytest tests/ -v 2>&1 | tee logs/latest.log
```

**Result:** 91 passed, 0 failed, 0 skipped in 40.96 s (exit code 0, zero warnings). 90 earlier tests + 1 new (`test_h1b_truncated_trajectories_are_right_censored_as_negatives`).

**1. Outcome precedence**

- Order is now: (1) engineering failure, (2) accuracy gain with non-inferior cost, (3) negative accuracy effect, (4) mixed trade-off, (5) equivalent accuracy with efficiency gain, (6) practical equivalence, (7) inconclusive. Seven rules, six outcomes.
- A `Delta` interval of [-1.5, -0.5] pp with `R_high < 0.90` is `negative_accuracy_effect`. Under `1b52860` it was `positive_joint_effect` / `equivalent_accuracy_efficiency_gain`. This supersedes the corresponding note in the Step 7 entry.
- Rules 2-4 remove every interval that excludes zero, so the two equivalence rules are reached only when `Delta_low <= 0 <= Delta_high`. The test checks this on the 9 x 9 x 7 x 7 grid of bounds around the thresholds, together with: every interval with `Delta_high < 0` is negative, and no interval with `Delta_low > 0` gets the efficiency subtype.
- Section 6.1 of the pre-registration: table reordered, the bullet about the earlier ordering removed, and replaced by the statement that a significant Pass@8 loss is always outcome 3.

**2. H1b right-censoring**

- `extract_pre_onset_windows` reads an optional `truncated` flag (default `False`). A truncated trajectory is not eligible as a negative for onset `t` unless it has at least `t + 64` tokens. Trajectories that ended on a stop token are unaffected.
- With onset 200 and W = 64: a truncated trajectory of 230 or 263 tokens is excluded; one of 264 tokens is eligible; a complete trajectory of 200 or 230 tokens is eligible; a trajectory without the flag behaves as complete.
- The summary reports `censoring_rule`, `num_truncated_trajectories` and `num_censored_negative_exclusions`. Records are unchanged and still carry no length or truncation field.
- This closes the gap noted in Step 7, where the rule was stated in the document but left to the caller.

**Warnings, edge cases, open blockers**

- The censoring applies to the choice of negatives only. A truncated trajectory with its own failure onset remains a positive.
- `num_censored_negative_exclusions` counts (positive, candidate) pairs, so one truncated trajectory can be counted once per positive it was excluded for.
- Other open items from Step 7 are unchanged.


## Step 9 — Gemma EdgeThink competition amendment, correctness-gated length reward, budget frontier

- **Timestamp:** 2026-12-01T01:37:16Z
- **Commit:** on top of `7af5d7d`; this entry is committed together with the Step 9 changes.
- **Environment:** Windows 11, Python 3.12.10, torch 2.5.1+cpu, pytest 9.1.1 (CPU only).
- `docs/preregistration.md`, `configs/protocol.yaml` and `configs/pilot.yaml` are byte-identical to `7af5d7d`. The tag `preregistration-v3.2` has not been created; it belongs on `7af5d7d`.

**Files changed**

- `docs/COMPETITION_AMENDMENT_EDGETHINK.md`, `configs/competition_edgethink.yaml` (new)
- `objectives/efficiency_reward.py` (new), `objectives/__init__.py`
- `evaluation/stats.py` (`compute_budget_frontier`), `evaluation/__init__.py`
- `tests/test_edgethink.py` (new)
- `docs/RUN_LOG.md`
- Untracked, local only: a new section in `reference/halo/SEAM_MAP.md`.

**Command**

```
python -m pytest tests/ -v 2>&1 | tee logs/latest.log
```

**Result:** 98 passed, 0 failed, 0 skipped in 34.20 s (exit code 0, zero warnings). 91 earlier tests + 7 new in `tests/test_edgethink.py`.

| Area | Test |
|---|---|
| config parity, amendment references | `test_competition_config_matches_code_and_protocol` |
| reward formula | `test_correctness_gated_length_reward_formula` |
| TRL-style callables | `test_trl_reward_callables_use_completion_ids` |
| batch-scaled advantages | `test_batch_scaled_advantages_are_stable_on_tight_groups` |
| diagnostics and Day-5 gate | `test_group_diagnostics_and_day5_readiness_gate` |
| distortion sampling weights | `test_distortion_sampling_weights_mix_high_and_uniform` |
| fixed-budget frontier | `test_budget_frontier_values_monotonicity_and_labels` |

**Key numbers**

- Reward (lambda 0.25, cap 2.0, B = 2048): 1.0 for L <= 2048; 0.875 at 3,072; 0.75 at 4,096; 0.50 at 6,144 and beyond. Wrong, malformed, unclosed, repeated-marker and thought-only-boxed completions score exactly 0 at every length.
- Tight all-correct group with lengths [1900, 2000, 2050, 2052] in a mixed batch: largest |advantage| 6.03e-04 under batch scaling with the 0.05 floor, against 1.31 under per-group standardization. All-wrong group: advantage exactly 0 for every member.
- Distortion sampling on 8 traces: probabilities 0.1875 on the four high-distortion traces and 0.0625 on the rest; total mass on the high stratum 0.75.
- Budget frontier, synthetic paired arms (300 problems, n = 8, baseline twice as long): at 2,048 tokens the difference is 19.7 pp, 95% CI lower bound 17.7 pp; at 8,192 tokens it is exactly 0.

**Checked against sources**

- Halo `99d71e5`: `halo/trainers/grpo/objective/advantages.py`, `halo/configs/grpo.py:129-176`, `halo/trainers/grpo/online.py:218-224, 240-274, 312-381`, `halo/rewards/trl_reward_functions.py`, `halo/rewards/graders/verifiable.py`, `scripts/training/grpo/online.py:139, 211-213, 276-301` were read line by line. `batch_normalized_grpo_advantages` reproduces `group_relative_advantages(..., scale_rewards="batch", std_floor=...)` for a batch with no unscorable completion; the test compares it with the formula written out independently, not with Halo's code, which cannot be imported here.
- arXiv abstracts of OnQ (2610.29378), QUASAR (2608.13966) and LACONIC (2602.14468) were read; the amendment describes each from its abstract only.

**Specifications written into the amendment that were not given; confirm**

- Recorded consequences for v3.2: the matched pair is trained at the pilot budget, not at 2,000 prompts per arm; at Level 1 no EOPD arm exists and H1c cannot be evaluated from sprint artifacts; Continued QAD is not trained in the sprint; the confirmatory n = 8 evaluation of the matched pair moves to Dec 11-28.
- Rule that confirmatory checkpoints, decode configuration and analysis code are frozen and hashed before any sealed MATH-500 completion is generated.
- Pilot selection: `dev_math` accuracy; within 1.0 pp, lower tokens per correct; then Vanilla OPD.
- Distortion proxy `D_t` is the top-64 teacher-renormalized forward KL from the teacher cache against the W3 PTQ model; the high stratum is the upper half by `S_i`.
- `max_penalty_saturated` is true at `excess_ratio >= c_max` (from exactly 3B), for rewarded completions only.
- `premature_eos_rate` floor of 16 tokens.
- Level 3 content beyond Level 2 (longer runs, secondary benchmark).
- Pilot budget per arm and the Day-5 prompt slice are left as "locked at Gate 4".

**Warnings, edge cases, open blockers**

- **Fifth Halo patch item.** Halo's online GRPO script builds reward functions from configured reward terms and registered graders; it does not take an arbitrary callable from config. Using our reward needs a new reward term with a registered grader, or a replacement of `reward_funcs` in the script.
- **TRL behavior not verifiable here.** Whether TRL 1.14.2 passes `completion_ids` to reward functions and whether it decodes completions with special tokens skipped is not visible in the Halo clone. If special tokens are skipped, the channel markers disappear and every completion would score 0. The callables accept a `decode_fn` that rebuilds the text from `completion_ids`; this must be exercised in the Gate 3 smoke run.
- **Mixture vs. stratum mass.** "50% high-distortion / 50% uniform" is implemented as a mixture, so the high stratum receives 75% of the draws when it is half the pool.
- **Frontier fields.** `pass_at_1` and `within_budget_correct_rate` are the same number for equal sample counts; both names are returned.
- **Unscorable completions.** Halo excludes unscorable rows from the batch std and the group mean through a validity mask. The standalone reference has no such mask and matches Halo only when every completion is scorable.
- **Competition Terms.** Section 4.2 and the track names are as supplied and have not been checked against a published document.
- **Sealed-benchmark contact.** The sprint evaluates on MATH-500 before the confirmatory evaluation. The freeze-and-hash rule above is what keeps that from informing confirmatory decisions; it is a procedural safeguard and has to be carried out on Dec 6.
- Nothing in this step has run on a GPU or inside Halo.


## Gate 1-2 bring-up — Halo 1.3.0 seam audit, port, general retention harness, probe CLI (CPU only)

- **Timestamp:** 2026-12-02T05:57:19Z
- **Repository:** private Halo 1.3.0 copy, branch `work`, base `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`. First entry executed in this repository.
- **Commits:** `562c1373` (base commit and seam audit), `20c20de5` (port); this entry is committed together with the third commit, on top of `20c20de5`.
- **Environment:** Windows 11, Python 3.12.10, torch 2.5.1+cpu, numpy 2.1.3, sympy 1.13.1, transformers 4.57.6, pytest 9.1.1. No GPU, no Halo install, `whitehalo` not installed. Nothing below ran on a GPU, inside the Halo image, or against a rollout server.

**Files changed**

- Commit 1: `competition/submission.yaml` (the `base_commit` line written by `setup.sh`), `docs/HALO_130_SEAM_AUDIT.md`.
- Commit 2: `quantization/`, `objectives/`, `evaluation/`, `data/`, `integrations/`, `manifests/`, `configs/edgethink/{competition_edgethink,protocol,pilot}.yaml`, `configs/edgethink/precision_manifest.json` (new), `docs/{COMPETITION_AMENDMENT_EDGETHINK,preregistration,RUN_LOG}.md`, `tests/edgethink/` (8 ported test files, `conftest.py`, `test_quantization_hardening.py`).
- Commit 3: `evaluation/general_retention.py`, `evaluation/__init__.py`, `integrations/halo/snapping_sender.py`, `integrations/halo/__init__.py`, `scripts/edgethink/gate12_probe.py`, `tests/edgethink/test_general_retention.py`, `tests/edgethink/test_gate12_probe.py`, `docs/RUN_LOG.md`.

**Commands**

```
python -m pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log
python scripts/edgethink/gate12_probe.py check-env
```

**Results**

| Command | Passed | Failed | Skipped | Exit |
|---|---|---|---|---|
| `pytest tests/edgethink/` | 193 | 0 | 0 | 0 (138.02 s) |
| `gate12_probe.py check-env` | 13 | 1 | 1 | 1 |

- Tests: 98 ported (the prework count, unchanged) + 4 quantizer hardening + 61 general retention + 30 probe.
- `check-env` fails on one check: `whitehalo_1_3_0` (neither `whitehalo` nor `halo` is installed on this machine). The GPU, driver and OS checks are skipped because there is no CUDA device. Every repository check passes.

**Key numbers**

- Port: 28 files are byte-identical to prework commit `5968881`. Changed against it: the eight test files (repository root and `configs/edgethink/` lookups), `conftest.py`, `quantization/ste.py`, `quantization/wrap.py`, `docs/RUN_LOG.md`.
- Repository: 50,473,861 bytes tracked; 1,656,847 bytes added since the base, history included; largest added file `manifests/gemma4_module_manifest.json`, 543,421 bytes; no symlink, submodule or nested `.git` added; `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore` identical to the base and untouched in history.
- Toy model (`--cpu-toy`: 4 layers, 2 of them KV-sharing, hidden 128, vocabulary 160, BF16): 24 wrapped linears = 5 x 4 + 2 x 2, 589,824 trainable parameters, 0 manifest violations.
- `probe-model --cpu-toy` (chunk 256, top-64, `final_norm=None`, soft cap 30.0): QAD loss 0.2804; both rows end on a stop token the model sampled on the first attempt (lengths 9 and 11); smallest gradient magnitude at the position that predicts the stop token 1.465e-03; largest at the stop token and the padding after it exactly 0 over 8 positions; prompt positions exactly 0. FP32-moment `AdamWBF16` state 4,718,592 bytes = 2 x 4 bytes x 589,824. Halo's `AdamWBF16` and the dense-tower refusal: not measurable here (Halo does not import on this machine).
- `probe-sync --cpu-toy` (in-process engine, 12 pushes): 24 of 24 wrapped weights snapped and 35 tensors forwarded per push; log-prob parity at confident positions exactly 0 nats; trainer movement 0.2195 nats in the attention round, 0.0751 in the MLP round, 0.0132 in the smallest single-kind round (`k_proj`); the engine followed each one exactly. Exact zeros hold because trainer and engine run the same CPU kernels and will not hold against vLLM.
- `probe-resume --cpu-toy`: losses 0.671516, 0.603666, 0.860876, 0.864139, 0.608966 in the continuous run and identically after 2 steps, checkpoint, fresh model and 3 steps; parameter checksums equal; max abs weight difference 0.0.
- `check-packed --cpu-toy`: 3-bit pack and unpack reproduces all 24 snapped weights; 3.1250 bits per weight; verdict `token_efficiency_only`.

**What the probes were shown to catch (failure injection, CPU)**

- A mask that supervises padding fails the post-stop and prompt gradient checks.
- An engine that drops one projection kind (`up_proj`) fails that kind's round with an engine movement of exactly 0; an engine that drops everything fails every round.
- A prefix cache that survives an update is reported as "explicit reset required"; with no working reset it fails.
- A resume that restores weights without the optimizer state fails the weight comparison.
- A wrong layer count, a symlink, a submodule entry, a nested `.git`, a file over 10 MB, an edited protected file (also when reverted later), a tracked `logs/` file, a token-shaped string and a wrong base commit each fail `check-env`.

**Findings from the seam audit** (`docs/HALO_130_SEAM_AUDIT.md`, read-only, nothing executed)

- Halo 1.3.0 refuses weight sync into dense Gemma 4 E4B at the config (`weight_push.py:166-196, 304-319`); `GEMMA4` sets no `synced_dense_towers` (`family_specs.py:208-215`). Not patched.
- Halo's push sends `named_parameters()` storage, which is the master weight of a wrapped layer. `integrations.halo.SnappingSender` replaces it by the snapped weight; it is not yet installed in a trainer.
- No Halo client method is called `reset_prefix_cache`. vLLM's cache is cleared by the `/pause` that opens an update.
- `entropy_coef` must be 0.0 with `use_chunked_grpo_logprobs`. Offline GRPO has no batch-scaled floored advantage method.

**Decisions taken here that were not given; confirm**

- `evaluation/general_retention.py` scores completions; it does not generate them. No item set for IFEval, MMLU-Pro or BFCL is in the repository, and there is no generation driver yet.
- "Non-math MMLU-Pro" excludes the `math` category only. Physics, engineering and the other quantitative categories stay.
- The IFEval checkers are 15 deterministic constraint kinds written for this harness, not the official IFEval instruction registry. Sentence splitting does not special-case abbreviations.
- Tool-call argument equality: key order ignored, numbers by value (3 equals 3.0), strings case- and whitespace-insensitive, lists ordered, a string never equals a number. A JSON-form call counts as correct but not as structurally compliant.
- Retention: a category is flagged strictly below 0.95 of BF16; a zero BF16 score flags the category; thinking-on and thinking-off IFEval sub-scores are reported as warnings and do not change the pass decision.
- `probe-sync` tolerances (0.15 nats parity, 0.5 of the trainer's movement, 0.05 nats for staleness) are uncalibrated defaults.
- `precision_manifest.json` lists `path_c` as `not_defined`: the brief names Path C without describing it.
- The ledger's ring-fence column names the 55 / 30 / 15 buckets without defining them.

**Warnings, edge cases, open blockers**

- **Not run anywhere:** `load_real_probe_model` (it assumes `model.model(...).last_hidden_state` is the post-norm hidden state), `LiveVLLMEngine`, the Halo `AdamWBF16` construction, and every non-toy path of `probe-model`, `probe-sync`, `probe-resume` and `check-packed`. They are written against the audited line numbers and have to be exercised in the Halo image on Gate 1.
- **Path A is blocked** until the dense Gemma 4 gate is lifted and `probe-sync` passes against live vLLM. `probe-sync` itself bypasses that gate (it calls `sync_weights_to_client` directly), so it can run first.
- **`whitehalo` is missing on this machine**, so `check-env` exits 1 here.
- **`ruff` was not run** (not installed here). Halo's configuration (line length 119, no inline imports) applies to the whole tree. The probe keeps six lazy imports of Halo and transformers, marked `noqa: PLC0415`; `evaluation/general_retention.py` and the two new test files have 14 lines over 119 columns; the ported modules were never checked against Halo's rule set.
- **`data/` is ignored by Halo's `.gitignore`** (`/data/`). Its four files were added with `git add -f`; a new file there is ignored silently unless forced.
- **Not ported:** `scripts/build_dataset_splits.py`, `build_gemma4_manifests.py`, `build_hesitation_tokens.py` (not in the task list). The manifest's `finetune.dataset_code` will need the first.
- **DTensor:** the quantizer is tested on a real one-rank CPU `DTensor` for quantize, backward and snap. `F.linear` on DTensor operands is not exercised: torch 2.5.1 fails in its own einsum strategy on a one-rank CPU mesh.
- **Submission prerequisites still empty:** the Acknowledgment line in `competition/SUBMISSION.md` and `track` in `competition/submission.yaml`, which Halo's `AGENTS.md` asks for before work starts. Both need the participant.
- `sympy` and `math_verify` availability inside the Halo 1.3.0 image is unverified; the grader backend must be the same for the base model and ours.
- The ported documents still describe the Nov 30 plan (Halo `99d71e5`, a Hugging Face secondary track, a Dec 10 9:00 AM PST deadline). The current values (Halo 1.3.0, `ft-gemma`, Dec 10 11:59 PM CET) are not yet written into an amendment.


## Gate 1-2 preparation — sign-off, pre-GPU audit fixes, runtime patch, Modal and HF Jobs launchers (CPU only)

- **Timestamp:** 2026-12-02T06:56:30Z
- **Commits:** `e3db3158` (sign-off and hygiene), `c81e2121` (audit fixes and runtime patch); this entry is committed with the third (launchers), on top of `c81e2121`.
- **Environment:** as the previous entry (Windows 11, Python 3.12.10, torch 2.5.1+cpu, no GPU, Halo not importable). `modal` 1.4.2 and `huggingface_hub` 0.36.2 are installed. No job was launched and nothing was spent.

**Files changed**

- Commit 1: `competition/SUBMISSION.md`, `competition/submission.yaml` (`track`, `extra.model`), `scripts/edgethink/build_dataset_splits.py` (ported from prework `5968881`), `configs/edgethink/precision_manifest.json` (`path_c`), `docs/COMPETITION_AMENDMENT_EDGETHINK.md` (2026-12-02 addendum), `docs/HALO_130_SEAM_AUDIT.md`, `docs/RUN_LOG.md` (ring-fence buckets).
- Commit 2: `scripts/edgethink/gate12_probe.py`, `integrations/halo/snapping_sender.py`, `integrations/halo/runtime_patch.py` (new), `integrations/halo/__init__.py`, `tests/edgethink/test_runtime_patch.py` (new), `tests/edgethink/test_gate12_probe.py`, `tests/edgethink/conftest.py`, `tests/edgethink/test_quantization_hardening.py`.
- Commit 3: `scripts/edgethink/modal_gate12.py`, `scripts/edgethink/hf_jobs_probe_sync.py` (new), `tests/edgethink/test_gate12_probe.py`, `docs/RUN_LOG.md`.

**Commands**

```
python -m pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log
python scripts/edgethink/gate12_probe.py check-env
```

**Results**

| Command | Passed | Failed | Skipped | Exit |
|---|---|---|---|---|
| `pytest tests/edgethink/` | 218 | 0 | 1 | 0 (161.59 s) |
| `gate12_probe.py check-env` | 13 | 1 | 1 | 1 |

- Tests: 193 earlier + 12 in `test_runtime_patch.py` (one skipped: it runs only where Halo imports) + 14 new probe tests (DTensor sender path, real-model loader against a stand-in `transformers`, container mode of `check-env`, Modal and HF Jobs command construction).
- `check-env` still fails on `whitehalo_1_3_0` alone: `whitehalo` is not installed on this machine.

**Key facts**

- Manifest: `competition/submission.yaml` parses and holds the same 45 leaf keys with the same types as the template at `e4048dd7`; the values that differ are `track`, `base_commit` and `extra`. `final_review` is `false`.
- Path B: `group_rows.py:47` always calls `compute_group_advantages` and `:94` maps with `remove_columns=dataset.column_names`. A dataset-supplied `advantage` column cannot reach the offline trainer.
- `enable_dense_gemma4_sync` updates the live `GEMMA4` spec in place (`object.__setattr__` on the frozen dataclass). The family tuple, the model-type index and `EPGemma4MoELayer.FAMILY` hold that one object, so nothing goes stale; the function still checks each reference and repoints any that another object had taken.
- `install_snapping_weight_sync` replaces `trainer.vllm_generation.sync_weights`, because Halo binds the push there at construction (`online.py:209`); replacing `trainer._distributed_sync_weights` alone would not be called.
- Local CLIs (read-only checks): `modal` 1.4.2, profile `<private-workspace>` active, no Modal secret defined; `hf` 0.36.2, not logged in. `huggingface-jobs.md` asks for `huggingface_hub >= 1.8.0` for `-v hf://` mounts, so the HF Jobs helper cannot submit from this machine as it is.

**Warnings, edge cases, open blockers**

- **Still not run:** every real-model, Modal and Hugging Face Jobs path. `modal_gate12.py` builds its app against the installed `modal` 1.4.2 without launching; `hf_jobs_probe_sync.py` has only printed its commands.
- **`import halo` in the Modal container resolves to the checkout's `halo/`**, because `/opt/edgethink` precedes `/workspace` on `PYTHONPATH`. `check-env --container-runtime` compares the two trees and fails if a Python file differs.
- **`SUBMISSION.md` names `modal` as a best-use track; `partner_tracks` in the manifest is still `[]`.** The template asks for the two to be kept in step; the manifest list was left as instructed until Modal has actually been used.
- **HF Jobs upload visibility.** `hf jobs run -v <dir>` uploads the staged checkout to a Hugging Face bucket, and personal buckets are public by default. The helper prints this; the bucket must be private before `--submit`.
- **Under FSDP2 the snapping sender matches by name only.** If Halo's hub renaming changes a decoder-linear key, the layer is not snapped and `require_complete` stops the push; it cannot leak, but it would block Path A until a name map is added.
- `probe-resume` on the real model writes a checkpoint of master weights and FP32 optimizer moments, on the order of 45 GB, to the container's local disk; the Modal function sets no memory reservation.
- The Modal function attaches no Hugging Face secret by default (the model is not gated). Set `EDGETHINK_MODAL_HF_SECRET` once a secret exists.


## Pre-GPU build-out — retention suites, token-balanced mixer, fresh-math eval, training launchers (CPU only)

- **Timestamp:** 2026-12-02T07:42:44Z
- **Commits:** `b172baf5` (retention suites and driver), `2f69b2fa` (mixer and mask), `89a24247` (fresh math and competition eval), `d9567dac` (launchers and recipes); this entry is its own commit on top of `d9567dac`.
- **Environment:** as before (Windows 11, Python 3.12.10, torch 2.5.1+cpu, no GPU, Halo not importable). No job was launched, nothing was spent, no model output was generated on MATH-500.

**Files changed**

- `b172baf5`: `evaluation/general_retention.py`, `evaluation/prompting.py` (new), `evaluation/generation.py` (new), `evaluation/__init__.py`, `scripts/edgethink/build_retention_suites.py` (new), `scripts/edgethink/run_retention_eval.py` (new), `manifests/retention_suites_sha256.json` (new), `tests/edgethink/test_retention_pipeline.py` (new).
- `2f69b2fa`: `scripts/edgethink/token_balanced_mix.py`, `tests/edgethink/test_token_balanced_mix.py` (new).
- `89a24247`: `evaluation/fresh_math_generator.py` (new), `evaluation/__init__.py`, `scripts/edgethink/eval_competition.py` (new), `tests/edgethink/test_fresh_math_and_eval.py` (new); a deduplication correction in `token_balanced_mix.py`.
- `d9567dac`: `scripts/edgethink/launcher_common.py`, `train_qad.py`, `train_grpo.py` (new), `configs/edgethink/recipes/*.yaml` (4, new), `tests/edgethink/test_training_launchers.py` (new); `eval_competition.py` also writes `rollouts.jsonl`.

**Commands**

```
python scripts/edgethink/build_retention_suites.py --download
python scripts/edgethink/build_retention_suites.py --verify
python -m pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log
python scripts/edgethink/gate12_probe.py check-env
```

**Results**

| Command | Passed | Failed | Skipped | Exit |
|---|---|---|---|---|
| `pytest tests/edgethink/` | 303 | 0 | 1 | 0 (167.16 s, no warning) |
| `gate12_probe.py check-env` | 13 | 1 | 1 | 1 |
| `build_retention_suites.py --verify` | manifest matches | | | 0 |

- Tests: 218 earlier + 38 retention pipeline + 11 mixer and mask + 9 fresh math and competition eval + 27 launchers. The skipped test runs only where Halo imports.
- `check-env` fails on `whitehalo_1_3_0` alone, as before. Repository: 50,901,244 bytes tracked; 2,669,414 bytes added since the base, history included; largest added file 543,421 bytes; `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock` and `.gitignore` identical to the base.

**Retention suites, frozen in `manifests/retention_suites_sha256.json`** (19,717 bytes; row keys and checksums only)

All three public sources were read anonymously on 2026-12-02; none is gated.

| Source | Revision | License | Rows read |
|---|---|---|---|
| `google/IFEval` | `966cd89545d6b6acfd7638bc708b98261ca58e84` | Apache-2.0 | 541 |
| `TIGER-Lab/MMLU-Pro` (test) | `b189ec765aa7ed75c8acfea42df31fdae71f97be` | MIT | 12,032 |
| `gorilla-llm/Berkeley-Function-Calling-Leaderboard` | `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda` | Apache-2.0 | simple 400, multiple 200, irrelevance 240 |

| Suite | Items | Composition | JSONL SHA-256 |
|---|---|---|---|
| `ifeval` | 160 | 80 thinking on, 80 off; 510 of 541 rows eligible (31 need language detection) | `a9e6396bf7513a2d81bde7a925172802c3405c33af67b966ee70677903e25342` |
| `mmlu_pro_non_math` | 240 | 13 categories, 18 or 19 each; 1,351 math rows excluded | `291e55b9922d5146ef6ad58bcb43eab0755779bc77a46c2514ddcce79785e84d` |
| `dev_math` | 150 | the frozen split, checksum checked against `dataset_splits_sha256.json` | `a466f89afd1a62aca343770324a7390edb707789c384df2b1062f462d834c4de` |
| `bfcl_tool_use` | 160 | 120 call (80 simple, 40 multiple), 40 irrelevance | `7defe1ba345a412e8c8e736d72d7da69033cb63ab59e0bf4afcf31408246861d` |

Selection seed 20261202. IFEval quotas by first instruction group: change_case 21, combination 17, detectable_content 9, detectable_format 36, keywords 28, length_constraints 24, punctuation 10, startend 15.

**Key numbers**

- Mock backend at skill 1.0 on the frozen suites: MMLU-Pro 1.000, `dev_math` 1.000, BFCL 1.000. This shows that the tool-call rendering, the parser, the expected-call conversion and the math grader agree on all 550 items; it says nothing about a model.
- Official IFEval ids: 24 mapped, 12 new checker kinds beside the harness's 15; `language:response_language` refused.
- Mixer, categories with rows of 400, 120, 40 and 60 tokens: every share within 0.01 of 0.77 / 0.09 / 0.075 / 0.065 by tokens, while general QA holds more than twice its token share of the rows.
- Fresh math: 720 problems (120 per family, seed 20261203), solver and verifier agree on all, 11 variants; five families re-derived a third way for every problem. 1,200 more at another seed also agree.
- Path B advantage patch against `objectives.batch_normalized_grpo_advantages`: max absolute difference at most 1e-7 on six groups; a group of near-tied rewards keeps advantages below 1e-3, where per-group z-scoring gives more than 1.
- Cached-teacher QAD on the toy model: six steps, resumed from the step-2 checkpoint into a fresh model, losses and every parameter identical.

**Defects found by the tests and fixed in these commits**

- Deduplication removed training rows that resemble each other: rows from one template share 13-word runs, and `data.dedup` treats that as an internal duplicate. The mixer and the generator now remove only matches with an evaluation or reference set and report the rest.
- The CRT verifier searched one period but took the period from the solver. It now takes it from the moduli.

**Decisions taken here that were not given; confirm**

- Math prompts end with "Put your final answer in \boxed{}." in the user message (`evaluation/prompting.py`). The GRPO recipes pass the same sentence as `system_prompt` instead, as Halo's shipped Gemma recipe does. Evaluation and training therefore phrase the instruction in different turns; one of the two should change before Gate 4.
- IFEval word and sentence counts use this harness's counters, not NLTK, and the two case instructions do not check the language. Scores are comparable across our checkpoints, not with published IFEval numbers.
- MMLU-Pro quotas are equal per category, not proportional. BFCL call items are single-turn Python `simple` and `multiple` only.
- `eval_competition.py` refuses MATH-500 without `--sealed-ok`, and refuses an output directory inside the repository.
- Path A refuses to start without a passing non-toy `probe-sync` report. The cached-teacher QAD mode is a fallback: it does not use Halo's trainer.
- In the mixer a pool may miss its token target by a quarter of the 0.01 tolerance; a mix that still lands outside 0.01 raises.
- Fresh problems that share a 13-word run with a reference prompt are removed with it. With real `train_math` and `dev_math` none is removed.

**Warnings, edge cases, open blockers**

- **Nothing here has run on a GPU, in the Halo image, or against Halo.** The launchers are tested against stand-ins for Halo's three training scripts. Whether Halo's parser accepts the four recipes, and whether its trainers accept a model whose linears are `STEQuantizedLinear`, is unknown until Gate 3.
- **The vLLM and `transformers` backends of `evaluation/generation.py` are unrun.** The vLLM backend renders the prompt locally with the hub chat template and calls `/v1/completions`; Halo's RL recipes pin a different template (`jinja-templates/gemma4/gemma4-reasoning-effort.jinja`). The two must be reconciled before retention numbers and RL rollouts are compared.
- **Path B's batch is the whole offline dataset.** One divisor is computed from all stored rewards; the online arm computes it per generation batch. The two are the same formula on different batches.
- `python -m evaluation.fresh_math_generator` prints a `RuntimeWarning` about the module being imported twice, because `evaluation/__init__.py` exports it. The output is unaffected.
- `reference/` (the frozen splits and sealed problem files, copied from the prework repository) and `artifacts/` are local only. `--verify` needs `artifacts/retention_sources/` and `reference/datasets/splits/dev_math.jsonl`.
- Still open from earlier entries: `whitehalo` is not installed here; `ruff` has not been run (new code is kept within 119 columns by hand, and lazy imports carry `noqa: PLC0415`); `SUBMISSION.md` names `modal` while `partner_tracks` is `[]`.


## Gate 1-2, first live run on a Modal H100 — environment passes, the model load fails

- **Timestamp:** 2026-12-02T13:44:22Z to 13:49:53Z (the whole command); run id `20261202T134828Z`.
- **Commit:** run from `8619f000` (pre-flight fixes, below); this entry is committed with the manifest and `submission.yaml` changes.
- **Platform:** Modal, profile's default workspace, one `H100`, Halo's own image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` unchanged, Volume v2 `edgethink-runs`.

**Command**

```
python -m modal run scripts/edgethink/modal_gate12.py --steps check-env,probe-model,check-packed 2>&1 | tee logs/modal_gate12_live.log
```

`probe-resume` was left out on purpose. Reports: `logs/modal_gate12_20261202T134828Z.json` and `logs/modal_gate12_live.log` (both local only), and `/mnt/halo/gate12/20261202T134828Z/` on the Volume.

**Result: 1 of 3 steps passed. Not retried.**

| Step | Exit | Seconds | Result |
|---|---|---|---|
| `check-env --container-runtime` | 0 | 3.7 | 8 passed, 0 failed, 1 skipped (git-history checks, which run locally) |
| `probe-model` | 1 | 50.2 | failed inside `from_pretrained`, before any measurement; no report written |
| `check-packed` | 1 | 12.6 | the same failure at the same load |

Image build (the one-time pull of the Halo image) 218.9 s, not on a GPU. Function wall-clock 68.4 s; about 85 s of H100 with the container start, about $0.09 at $3.95/h (ring-fence bucket 55).

**Measured by `check-env` inside the image**

| Fact | Value |
|---|---|
| GPU | NVIDIA H100 80GB HBM3, CUDA capability sm_90 (Hopper); one GPU requested |
| NVIDIA driver | 620.70.06 (the check needs R580 or newer) |
| OS, Python, torch | Linux x86_64, Python 3.12.3, torch 2.11.0+cu130 |
| `whitehalo_1_3_0` | pass: `halo` distribution 1.3.0 installed, image source tree declares 1.3.0. The `whitehalo` launcher itself is not in the image and was not installed. |
| `halo_tree_matches_image` | pass: 591 Python files in the checkout's `halo/` and 591 in the image's, none differing, CRLF read as LF |
| `base_commit` | `e4048dd7cbbfbc71dacf58281fa0f9063675af9f` as recorded |
| `sympy` | 1.14.0 |
| `math_verify` | not installed |
| `active_math_grader_backend` | `sympy` |

Two warnings Halo printed while `apply_family_patches` ran, both expected on this GPU: cuDNN SDPA is switched off on SM 9.0 (cuDNN 9.19.0 returns NaN in a masked query gradient, pytorch/pytorch#196678), and the wide-head SDPA patch forces the mem-efficient kernel process-wide.

**Not measured, because the model never loaded:** wrapped-linear count, trainable parameters, manifest violations, QAD loss, gradients, stop-token and padding gradients, peak VRAM under either optimizer, the live `dense_tower_refusal` text, pack round trip, bits per weight, runtime candidates. The packed verdict stays `token_efficiency_only` with `probe_status: not_run`.

**The failure**

```
  File ".../transformers/modeling_utils.py", line 1453, in _from_config
    model = cls(config, **kwargs)
  File ".../transformers/models/gemma4/modeling_gemma4.py", line 1973, in __init__
    super().__init__(config)
  File ".../transformers/modeling_utils.py", line 1258, in __init__
    self.config._attn_implementation_internal = self._check_and_adjust_attn_implementation(
  File ".../transformers/modeling_utils.py", line 1832, in _check_and_adjust_attn_implementation
    applicable_attn_implementation = self.get_correct_attn_implementation(
  File ".../transformers/modeling_utils.py", line 1885, in get_correct_attn_implementation
    self._sdpa_can_dispatch(is_init_check)
  File ".../transformers/modeling_utils.py", line 1666, in _sdpa_can_dispatch
    raise ValueError(
ValueError: Gemma4AudioModel does not support an attention implementation through
torch.nn.functional.scaled_dot_product_attention yet. [...] load your model with the argument
`attn_implementation="eager"` meanwhile.
```

Only the last 20 lines of stderr are kept by the runner, so the frames above `_from_config` are not in the report.

**Root cause (read from the code, not yet confirmed by a second run)**

- `google/gemma-4-E4B-it` is a composite with three sub-configs: `text_config` (`gemma4_text`), `vision_config` (`gemma4_vision`) and `audio_config` (`gemma4_audio`).
- `load_real_probe_model` passes one string for `attn_implementation` (what Halo's `apply_family_patches(config, "sdpa")` returns). transformers sets a string on the root config and on every sub-config (`PretrainedConfig._attn_implementation` setter).
- transformers 5.24.1's `Gemma4AudioModel` does not support SDPA. A model falls back to eager without complaint when SDPA is only the default, and raises when SDPA was asked for by name (`get_correct_attn_implementation`). The string asks every tower by name.
- Halo's own loader does the same thing: `halo/model_loading/parallel/whole_model.py:151-152` puts the one resolved string into the load arguments, and `halo/models/attention/selection.py:250-251` says a composite hands every sub-model the same label. Halo 1.3.0 documents and ships recipes for `google/gemma-4-26B-A4B-it` only (`human-docs/models.md:16`); no file in the repository names E4B. `text_only_model` is refused for `gemma4` (`agent-docs/models/gemma4.md:70`).

So this is not a defect of the probe alone. **It is likely that Halo 1.3.0's stock loaders fail on E4B in the same way with `attn_implementation: sdpa`**, which is what all four of our recipes set. That has not been run.

**Proposed fix, not applied**

Pass `attn_implementation` as a dictionary, which transformers accepts for composites: Halo's resolved label for the root, `text_config` and `vision_config`, and `eager` for `audio_config`. The probes and the training are text only, so the audio tower never runs and its attention implementation cannot change a number. The launchers already replace Halo's model loaders at run time and can pass the same dictionary. A CPU-only Modal function that builds the model from its config with that dictionary would confirm it for about a cent before another H100 run.

**Pre-flight fixes made before the run (commit `8619f000`)**

Found by reading the real-model path before spending:

- `check-env --container-runtime` compared `halo/` byte for byte; this checkout has CRLF endings (`core.autocrlf`), so all 591 files would have been reported as differing. CRLF is now read as LF.
- The real prompts used `apply_chat_template(tokenize=True)`, whose return type differs between transformers 4 and 5; they are now rendered to text and tokenized, as Halo does. This path was not reached in the run.
- The optimizer peak-memory measurement began while the first backward's gradients were still referenced, and emptied the allocator cache before the previous optimizer was freed. Not reached in the run.
- The upload to Modal included the local `reference/` directory (sealed benchmark problems). It is now excluded.

**Other changes in this commit**

- `configs/edgethink/precision_manifest.json`: `status: partially_probed`; `hardware` (SKU, driver, platform; `cuda_version` stays null, the probe that reads `torch.version.cuda` did not run); `halo` (image, observed Halo version, tree match, image runtime and grader packages). `optimizer.peak_vram_bytes`, `dense_gemma4_sync` and `packed_runtime` are unchanged: nothing was measured.
- `competition/submission.yaml`: `partner_tracks: ["modal"]`, matching `competition/SUBMISSION.md`. Section 6 (`partner.used`, `url`, `video`) is still empty.

**Local `hf` CLI (no job submitted, nothing spent)**

- `pip install -U "huggingface_hub>=1.8.0"` into the system Python was not run: a dry run showed it would install 2.5.0 and break the local `transformers 4.57.6`, which requires `huggingface-hub<1.0`. The CLI was installed apart from it with `uv tool install "huggingface_hub>=1.8.0"`.
- `hf --version`: 2.5.0. `hf auth whoami`: not logged in. `hf jobs run --help` lists `-v`, `--network-group`, `--network-alias` and the `h200` flavor that `hf_jobs_probe_sync.py` uses.
- To do by hand: `hf auth login` (a token with `job.write` and `repo.write`), then `hf buckets create edgethink-runs --private`.

**Open**

- The model load on E4B, above. It blocks `probe-model`, `probe-resume`, `check-packed`, `probe-sync` and, if Halo's loaders behave as read, every training launcher.
- `math_verify` is absent from the image, so grading inside the organizer's environment uses the `sympy` backend. Local grading must be checked against that backend, not against `math_verify`.
- `hf_jobs_probe_sync.py --bucket` must be given as `<user>/edgethink-runs`; a bare name ends in a traceback. `-v` with a Windows path holding a drive colon is untested.


## Gate 1-2 on a Modal H100 — passed on the real model after the per-tower attention fix

- **Timestamp:** 2026-12-02T14:32:24Z to 14:41:50Z (three Modal commands).
- **Commits:** `8043bf7d` (per-tower attention, CPU check, runner changes) and `c2ecc38e` (resume probe frees the previous model); the CPU check and the main run ran from `8043bf7d`, and `probe-resume` ran from `c2ecc38e`. This entry is committed with the manifest.
- **Platform:** Modal, Halo's own image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` unchanged, Volume v2 `edgethink-runs`, model `google/gemma-4-E4B-it@4ecc2ba6`.

**Commands and results**

| # | Command | Run id | Result | Function seconds | Est. cost |
|---|---|---|---|---|---|
| 1 | `python -m modal run scripts/edgethink/modal_gate12.py::check_e4b_attn_meta` | `20261202T143310Z_attn_meta` | passed, 8 checks, no GPU (4 CPU, 16 GiB) | 50.9 | under $0.01 |
| 2 | `python -m modal run scripts/edgethink/modal_gate12.py --steps check-env,probe-model,check-packed` | `20261202T143452Z` | 3 of 3 steps passed, 28 checks | 81.5 (about 102 with the container start) | ~$0.11 |
| 3 | `python -m modal run scripts/edgethink/modal_gate12.py --steps probe-resume` | `20261202T143901Z` | passed, 5 checks | 155.1 (about 161) | ~$0.18 |

GPU cost is container seconds at $3.95/h for one H100, ring-fence bucket 55. Modal also bills the CPU and the 64 GiB of host memory the GPU function now reserves; that is not in the estimate, and Modal's bill is authoritative. Reports: `logs/modal_attn_meta_20261202T143310Z_attn_meta.json`, `logs/modal_gate12_20261202T143452Z.json`, `logs/modal_gate12_20261202T143901Z.json` and the three `tee` logs (all local only), and `/mnt/halo/gate12/<run id>/` on the Volume.

**1. `check-attn` (CPU, model built from its config on the meta device)**

transformers 5.24.1, torch 2.11.0+cu130. For both labels, `sdpa` and `sdpa_flex_sliding`:

- The per-tower dictionary builds `Gemma4ForConditionalGeneration` through `AutoModelForImageTextToText` and through `AutoModelForCausalLM`: text tower on the label, vision tower `sdpa`, audio tower `eager`, 258 decoder linears wrapped, no violation.
- The single string fails with `ValueError: Gemma4AudioModel does not support an attention implementation through torch.nn.functional.scaled_dot_product_attention yet`. This is the failure of run `20261202T134828Z`, so the root cause read from the code is confirmed.
- Recorded beside it: without the root key `""` the build also succeeds and the root config falls to `sdpa`; without a vision entry the vision tower takes `sdpa` by default. The dictionary keeps the root key, so the root records the same label Halo's string would have put there.

**2. `check-env`, `probe-model`, `check-packed` (one H100)**

| Measurement | Value |
|---|---|
| GPU, driver, CUDA | NVIDIA H100 80GB HBM3 (sm_90), driver 620.70.06, CUDA 13.0 (torch 2.11.0+cu130) |
| `check-env` | 8 passed, 1 skipped; Halo 1.3.0; 591 of 591 `halo/` files identical to the image's |
| Loader | Halo's `auto_load_model`, with `enable_gemma4_audio_eager_attn` on; class `Gemma4ForConditionalGeneration`; backbone from `halo.hidden_state_backbone` (`Gemma4Model`) |
| Attention | Halo resolves `sdpa` to `sdpa_flex_sliding`; loaded with `{"": sdpa_flex_sliding, text_config: sdpa_flex_sliding, vision_config: sdpa, audio_config: eager}`; `effective_attn_implementation` reports `sdpa_flex_sliding` |
| Wrapped linears | 258 of 258, 0 manifest violations, no other trainable parameter |
| Trainable parameters | 3,890,216,960 |
| QAD loss (top-64 forward KL, chunk 256, soft cap 30.0) | 0.0904581, finite |
| Gradients | finite on 258 of 258 master weights, none all-zero; no frozen parameter touched |
| Rows | 2, lengths 18 and 23 tokens (prompts 16 and 21), each ended on a stop token the model sampled at the first attempt |
| Stop-token gradient | min abs 6.080e-06 (non-zero) |
| Post-stop padding gradient | 0 over 11 positions |
| Prompt gradient | 0 |
| Pack round trip | 258 of 258 layers exact, 3.125 bits per weight, 1,519,616,000 packed bytes, 0.751 s |
| Runtime candidates | Halo low-precision formats `mxfp8`, `mxfp4`, `nvfp4` (no integer grid); `vllm` and `compressed-tensors` not installed in this image |
| Packed verdict | `token_efficiency_only` |
| `sympy` / `math_verify` | 1.14.0 / not installed; grader backend `sympy` |

Peak GPU memory of one forward, backward and zero-learning-rate step, in bytes. The model alone holds 15,949,874,176.

| Optimizer | Peak allocated | Peak reserved | Optimizer state |
|---|---|---|---|
| `edgethink_adamw_bf16_fp32_moments` (`quantization.optim.AdamWBF16`) | 55,664,691,200 (51.84 GiB) | 56,264,491,008 (52.40 GiB) | 31,121,735,680 |
| `halo_adamw_bf16_bf16_moments` (`halo.optimizers.adamw_bf16.AdamWBF16`) | 39,291,177,984 (36.59 GiB) | 39,676,018,688 (36.95 GiB) | 15,560,867,840 |

Halo's optimizer holds half the state (2 bytes a moment against 4) and peaks 16.4 GB lower. Both were measured on two rows of 18 and 23 tokens, so the activations of a real batch come on top. Against the card's nominal 80 GB that leaves about 24 GB above our optimizer's reserved peak and about 40 GB above Halo's; the card's total memory was not read by the probe.

`dense_tower_refusal`, as Halo printed it for this config:

> model_type ['gemma4', 'gemma4_text'] is a spelling of the MoE family EPGemma4MoELayer, but this checkpoint has no routed experts: its gemma4_text text tower is dense, and no weight sync into a dense model under that spelling has been validated (agent-docs/infrastructure/rollout-servers.md#construction-gates).

`reject_unsyncable_config(config, "vllm")` raises a `ValueError` with the same text followed by "Online and environmental GRPO cannot train it. Train it offline: offline GRPO needs no server (agent-docs/training-methods/grpo/offline.md)." This matches section 1 of `docs/HALO_130_SEAM_AUDIT.md`; the runtime patch that lifts it was not applied.

**3. `probe-resume` (one H100)**

Five continuous steps against two steps, a checkpoint, a fresh model and three more steps, with `quantization.optim.AdamWBF16` at learning rate 1e-3 on fixed random-token batches:

- Losses, continuous: 5.119754314422607, 23.589181900024414, 15.948380470275879, 11.944780349731445, 10.28682804107666. Interrupted and resumed: the same five values, bit for bit.
- Parameter checksum after step 5: `59746ef56b34ca00c36c829140deb949ce08b5aff4b164fe296be2d559847d9a` in both runs.
- The checkpoint records step 2. It was written to the container's own disk and deleted.

The loss rises from 5.1 to 23.6 at the second step: 1e-3 is far too large a learning rate for this model, and the probe uses it only to make the weights move. It shows that a resume reproduces the run, not that the recipe trains.

**Changes**

- `8043bf7d`: `integrations/halo/runtime_patch.py` (`gemma4_attn_implementation`, `enable_gemma4_audio_eager_attn`, `tower_attn_implementations`); `scripts/edgethink/gate12_probe.py` (the real model loads through Halo's loader with the patch on and falls back to transformers with the same dictionary if that loader raises; checks `text_tower_attention`, `audio_tower_attention_eager`, `halo_loader`; new `check-attn`); `scripts/edgethink/modal_gate12.py` (`check_e4b_attn_meta`, 60 lines of stderr kept, 64 GiB host memory, `EDGETHINK_MODAL_MEMORY_MB`); `train_qad.py`, `train_grpo.py`, `launcher_common.py` (the patch is switched on before Halo's scripts load a model).
- `c2ecc38e`: `run_resume_probe` dropped the previous model only after the next was built, because `_release(state)` deleted its own argument and not the caller's reference. Found by reading before the run. Also fixes the cuBLAS workspace for deterministic cuBLAS.
- This commit: `configs/edgethink/precision_manifest.json` (`status: probed`; `hardware` with `cuda_version` 13.0; `optimizer.peak_vram_bytes`; `dense_gemma4_sync`; `packed_runtime`; a new `gate12` block with the run ids and the numbers above), and the ledger.

**Tests:** `python -m pytest tests/edgethink/ -v` 320 passed, 2 skipped (both run only where Halo imports). `gate12_probe.py check-env` locally: 13 passed, 1 failed (`whitehalo` is not installed on this machine), 1 skipped.

**Open**

- **The training launchers have still not run against Halo.** The per-tower patch is proven for the loader the probe uses (`auto_load_model`, as `resolve_trainer_model` calls it). `teacher_distill.py`, `online.py` and `offline.py` reach it through their own loaders, and those calls, the recipes' parsing and Halo's trainers on a model of `STEQuantizedLinear` layers are unrun. Halo's expert-parallel and tensor-parallel shells build from the config without these functions and are not covered; a single-GPU dense run does not use them.
- **`probe-sync` (Path A) is not run.** It needs a vLLM server beside the trainer. `vllm` is not in the `hopper-1.3.0` image; the helper uses Halo's `vllm-0.32.0-1.3.0` image on Hugging Face Jobs, and `hf` is not logged in on this machine.
- **Optimizer choice is open** (`optimizer.backend` is null). Our optimizer costs 16.4 GB more than Halo's on this model; which one trains is a decision for the Path Lock.
- **`sdpa_flex_sliding` compiles FlexAttention kernels.** The probes ran short rows. Compile time and memory at training lengths are unmeasured.
- `math_verify` is not in the image: grading in the organizer's environment uses the `sympy` backend.


## Gate 2 `probe-sync` on Hugging Face Jobs — prepared and verified dry; not run, the account has no credit

- **Timestamp:** 2026-12-02T14:50Z to 15:10Z.
- **Commits:** `599610ea` (helper, DNS wait, tests); this entry is committed with the manifest and one line of the helper's dry-run text.
- **Result:** no job ran and nothing was charged. Hugging Face Jobs refused a test job with `402 Payment Required`. Path A's gate is still open.

**Pre-flight**

| Check | Result |
|---|---|
| `python -m modal profile current` | `johannabraham72` |
| `hf auth whoami` | user `johannn05`, org `hugging-science`; the login is an OAuth session, which lists no per-scope permissions |
| Bucket `johannn05/edgethink-runs` (`hf buckets info`) | exists, `private: true`, empty |
| Bucket write | a 45-byte marker was copied in, listed and removed |
| `hf jobs hardware` | `h200`: 1x H200 (141 GB), 23 vCPU, 256 GB RAM, $0.0833/min, $5.00/h. The table has no availability column. |
| `hf jobs ls` (and `-a`) | no job, running or finished |
| Job write and billing | **failed**, below |

The login's scopes cannot be read, so job write access was tested the only way there is, with the cheapest job (`cpu-basic`, $0.0002/min, `python:3.12-slim` printing one line, 2 minute limit):

```
Error: Client error '402 Payment Required' for url 'https://huggingface.co/api/jobs/johannn05'
Pre-paid credit balance is insufficient - add more credits to your account to use Jobs.
```

`whoami` agrees: `billingMode: prepaid`, `canPay: false`, not Pro. The request was authorised and refused on billing, so the token itself can submit jobs. The organization `hugging-science` (team plan, `canPay: true`, role contributor) could host the jobs through `--namespace`; that bills the organization and was not tried.

**Changes (`599610ea`)**

- `scripts/edgethink/hf_jobs_probe_sync.py`
  - No local directory is mounted. The committed tree (`git archive HEAD` with `core.autocrlf` off, regular files only) is packed into a deterministic `artifacts/hf_jobs_checkout/edgethink_checkout.tar.gz` and copied to `hf://buckets/<bucket>/code/edgethink_checkout.tar.gz` with `hf buckets cp`, after `hf buckets info` returned `private: true`. A public or unreadable bucket ends the run before any upload.
  - The trainer runs `mkdir -p /tmp/edgethink && tar -xzf /outputs/code/edgethink_checkout.tar.gz -C /tmp/edgethink && PYTHONPATH=/tmp/edgethink:/workspace python /tmp/edgethink/scripts/edgethink/gate12_probe.py probe-sync --vllm-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000" --out /outputs/gate2/probe_sync.json`. The server job mounts nothing.
  - `vllm serve` gains `--max-model-len 16384` and `--gpu-memory-utilization 0.85`; both jobs get `NCCL_DEBUG=WARN`; the default `--timeout` is `1h`.
  - `--wait` polls both jobs every 20 s and cancels the server in a `finally` block. It ends when the trainer ends, when the server ends first, after the job timeout plus ten minutes, or when the trainer cannot be read five times in a row; in every case but the first the trainer is cancelled too. It then saves `logs/hf_probe_sync_vllm.log`, `logs/hf_probe_sync_trainer.log`, `logs/hf_probe_sync_jobs.json` and `logs/hf_probe_sync.json`.
  - A tree with uncommitted tracked changes is refused (`--allow-dirty` overrides). If the second job is refused, whatever started is cancelled by id and by name. `--namespace` is passed through.
- `scripts/edgethink/gate12_probe.py`
  - `_wait_for_host_dns(base_url, timeout=900.0)`, called in `LiveVLLMEngine.__init__` before Halo's client is built: that client calls `socket.gethostbyname` in its constructor (`halo/weight_sync/clients/base.py:256`), ahead of its own wait for the server. The client's `connection_timeout` is 900 s. The report gains `server_dns`.
  - `float(loss.detach())` at the two conversions (and in `train_qad.py`).
  - `--parity-tol-nats` stays 0.15.

**Deviations from the request, and why**

- `--wait` polls `hf jobs inspect` for both jobs where `hf jobs wait <trainer>` was named. A server that dies at start would otherwise leave the trainer waiting up to 30 minutes for a name and a port, at $5/h.
- The trainer's `HF_HOME` is `/tmp/hf`, not `/outputs/hf`: the 16 GB checkpoint is not written into the bucket.

**Verified without spending**

- `--secrets HF_TOKEN`: the CLI fills the value from `hf auth login` when `HF_TOKEN` is not in the environment (`cli/_cli_utils.py`, `_get_extended_environ`). Confirmed with `HF_TOKEN` unset: the dry run shows `HF_TOKEN=***`. The value is never printed by the helper.
- `hf jobs run --dry-run` accepts both commands as the helper starts them, with every flag resolved: network group and alias, the bucket volume, `HF_HOME=/tmp/hf`, the server flags.
- The archive of `599610ea`: 3,258 files, 25,259,979 bytes; no `.git`, `logs/`, `artifacts/`, `reference/` or `CLAUDE.local.md`; LF line endings; the two `skills` symlinks left out.
- **Git Bash rewrites the commands if they are pasted.** Run from Git Bash by hand, `-e HF_HOME=/tmp/hf` reached `hf` as `HF_HOME=C:/Users/.../Temp/hf` (MSYS path conversion). The helper starts `hf` from Python, where this does not happen; its dry-run text now says so.

**Tests:** `python -m pytest tests/edgethink/ -v` 328 passed, 2 skipped. New: the two job commands, the archive (committed bytes only, deterministic), the private-bucket refusals, the submit and wait flow against a stand-in CLI, the `finally` cancel after an error, a timeout, a dead server and an interrupt, and the DNS wait. `gate12_probe.py check-env`: 13 passed, 1 failed (`whitehalo` not installed on this machine), 1 skipped.

**`probe-sync` results:** none. No cycle ran, so there is no table of `snapped`, parity, stale-cache or delta numbers to record.

**Recommendation for the Path Lock** (recorded in `precision_manifest.json` under `gate12.path_lock_recommendation`; `paths.locked` and `optimizer.backend` are left null)

- **Path B**, with Path C as the fallback it already is. Path A's gate cannot be evidenced on the lock date. Halo 1.3.0 refuses weight sync into this checkpoint, and its own message says "Train it offline: offline GRPO needs no server". Path B runs on one GPU with no server, and Gate 1 showed the model loading through Halo's loader, wrapping to 258 layers and training a finite step. Path A stays worth one run of `probe-sync` if credit appears before training compute is committed: it needs about 15 to 20 minutes of two H200s, roughly $3.
- **Halo's `AdamWBF16`** (BF16 moments) for the runs that go through Halo's trainers. Those trainers build it themselves, so it needs no further patch, and it peaks 39.7 GB reserved against 56.3 GB. Not yet shown under it: a bit-exact resume. `probe-resume` ran with `quantization.optim.AdamWBF16`, which the cached-teacher QAD loop keeps using.

**Open**

- Credit on the Hugging Face account, or a decision to run under `hugging-science`, or another two-container host. Then: `python scripts/edgethink/hf_jobs_probe_sync.py --bucket johannn05/edgethink-runs --flavor-vllm h200 --flavor-trainer h200 --timeout 1h --submit --wait`.
- The `--wait` path is tested against a stand-in for the CLI. The JSON it reads (`id` from `hf jobs run --json`, `status.stage` from `hf jobs inspect --json`) was taken from the CLI's source, not from a live job.
- Whether a network-group alias resolves from the trainer, whether NCCL connects across the two jobs, and whether vLLM 0.32.0 takes the dense Gemma 4 keys are exactly what `probe-sync` would have shown.


## Gate 2 `probe-sync`, first live run on Hugging Face Jobs — stopped on a defect of the probe before the first push

- **Timestamp:** 2026-12-02T15:34:48Z to 15:40:30Z (the helper's whole run).
- **Commit:** run from `57b575a7` (the archive held 3,258 committed files, sha256 `a317181fcb3929a0...`). This entry is committed with the fix and the manifest.
- **Result: failed. No weight was pushed, so there is no parity, key or prefix-cache measurement.** Both jobs are ended; `hf jobs ls` is empty. Not retried.

**Command**

```
python scripts/edgethink/hf_jobs_probe_sync.py --bucket johannn05/edgethink-runs --flavor-vllm h200 --flavor-trainer h200 --timeout 30m --submit --wait 2>&1 | tee logs/hf_probe_sync_run.log
```

**Jobs** (namespace `johannn05`, network group `edgethink-gate2`, ring-fence bucket 55)

| Job | Id | Flavor | Started (UTC) | Ended (UTC) | Running | Final stage | Est. cost at $5.00/h |
|---|---|---|---|---|---|---|---|
| `edgethink-gate2-vllm` | `6b103ab82568543f63dd3e07` | `h200` | 15:35:29 | 15:40:09 (server shutdown in its log) | 279 s | CANCELED, by the helper | $0.39 |
| `edgethink-gate2-trainer` | `6b103abc219d723235d44d77` | `h200` | 15:35:32 | 15:39:35 | 243 s (`durations.running_secs`) | ERROR, exit 1 | $0.34 |

Total 522 H200 seconds, about $0.73 of the $10.00 of credit. Hugging Face prices by the minute; its bill is authoritative.

The helper saw the trainer's `ERROR` at its next poll, 24 s after the job ended, sent the cancel for the server at once, and the server's log shows its shutdown 9 s later. Saved, all local only: `logs/hf_probe_sync_run.log`, `logs/hf_probe_sync_vllm.log` (294 lines), `logs/hf_probe_sync_trainer.log` (510 lines), `logs/hf_probe_sync_jobs.json`. `gate2/probe_sync.json` was not written; the bucket holds only `code/edgethink_checkout.tar.gz`.

**The failure** (trainer log, complete)

```
server host nwa-6b103ab868a1d1e143a52333-vllm resolved after 0.0 s (1 lookups)
NCCL version 2.31.2+cuda13.3
[...] NCCL WARN NET/OFI Failed to initialize rdma protocol
[...] NCCL WARN NET/OFI aws-ofi-nccl initialization failed
Traceback (most recent call last):
  File "/tmp/edgethink/scripts/edgethink/gate12_probe.py", line 2243, in <module>
    sys.exit(main())
  File "/tmp/edgethink/scripts/edgethink/gate12_probe.py", line 2239, in main
    return args.handler(args)
  File "/tmp/edgethink/scripts/edgethink/gate12_probe.py", line 1661, in cmd_probe_sync
    report, checks = run_sync_probe(
  File "/tmp/edgethink/scripts/edgethink/gate12_probe.py", line 1544, in run_sync_probe
    raise ValueError(
ValueError: the probe row holds 10 distinct tokens besides its first; 12 rounds each need one to build a row the engine has not seen
```

The server's log holds no error: it was serving and idle when it was cancelled.

**Root cause**

A defect of the probe, not of Halo, vLLM or the platform. The row every round is scored on is the text `0 1 2 ... 399`. Gemma's tokenizer writes numbers digit by digit, so the row's 600 tokens are 11 distinct ones (`0` to `9` and the space). The probe takes one distinct first token per round to build a control row the engine has never seen, and a full probe has 12 rounds (initial, 3 cycles, 7 single-kind rounds, restore). The check is the first statement of `run_sync_probe` that can raise, so it fired after the model was loaded and the server reached, and before the first push.

Why it was not caught: the toy test builds its row from random prompts and has plenty of distinct tokens; the real row was never tokenized with the real tokenizer before the run. That check costs nothing: `tokenizer.json` is public and loads on a CPU. Done afterwards, it reproduces the failure exactly (600 tokens, 11 distinct, 10 besides the first).

**What the run did establish** (from the two logs)

| Fact | Evidence |
|---|---|
| The network-group alias resolves from the trainer | `nwa-6b103ab868a1d1e143a52333-vllm` resolved at the first lookup, 0.0 s |
| vLLM 0.32.0 serves dense Gemma 4 E4B | weights loaded in 2.33 s, model loading 24.7 s at 15.2 GiB; `Application startup complete` 229 s after the job started |
| `--max-model-len 16384` took effect | KV cache 1,880,256 tokens, 114.76 concurrent requests of 16,384 tokens |
| Halo's weight-sync client accepts the server | `/health`, `/server_info`, `/is_paused`, `/v1/models`, `POST /v1/completions`, `/get_world_size`: all 200 |
| An NCCL weight-transfer group forms across the two jobs | server: `Creating weight transfer engine: NCCLWeightTransferEngine`, then `POST /init_weight_transfer_engine` 200; NCCL 2.31.2 on both sides |
| NCCL uses sockets here | both sides warn that the OFI/RDMA plugin does not initialize; transfer speed over sockets is unmeasured |
| Both jobs started within 12 s of submission | scheduling 7 s for the trainer |
| The teardown works against the live service | job ids read from `hf jobs run --json`, stages from `hf jobs inspect --json`, cancel accepted, no job left |

**Not measured:** snapped layer counts, parity at confident positions (so nothing to set against 0.15 nats or against Halo's bound of 2.0 nats at positions above -1.0), per-kind key acceptance, the prefix cache, and the question the gate exists for: whether vLLM takes the dense Gemma 4 keys from a push. The table of rounds asked for is empty.

**Fix, in this commit, not run live**

- `gate12_probe.py`: `build_sync_row` takes the control rows' first tokens from the row and from a second text (four pangrams: 35 distinct tokens under the real tokenizer). `cmd_probe_sync` builds and checks the row from the tokenizer alone before the model is loaded or the server waited for, so this class of error ends the job in seconds. `run_sync_probe` takes `fresh_tokens`. Each round also records `parity_all_positions`, so a round that leaves no confident position still reports a number.
- `tests/edgethink/test_gate12_probe.py`: the defect with a digit-by-digit stand-in tokenizer; the same with the real tokenizer on CPU (runs when `tokenizer.json` is in the local cache, never downloads); control tokens from outside the row; the row check running before the model load.

**Still at risk in a second run** (unchanged by the fix)

- The probe adds noise of 0.25 times the mean magnitude to the master weights and does not undo it between rounds. After twelve rounds few positions may stay above -1.0 under the trainer, in which case the parity checks fail for lack of positions while the sync itself works. `parity_all_positions` would then be the evidence. `--perturb-scale` is uncalibrated.
- Every push sends the whole model over NCCL sockets, twelve times. The time per push is unknown.

**Tests:** `python -m pytest tests/edgethink/ -v` 332 passed, 2 skipped. `gate12_probe.py check-env`: 13 passed, 1 failed (`whitehalo` not installed on this machine), 1 skipped.

**Path Lock:** unchanged from the previous entry. Path A's gate is still not passed; the run removed three unknowns about the transport and none about the keys or the parity.


## Gate 2 `probe-sync`, second live run on Hugging Face Jobs — ran to the end; the engine follows the pushes; 6 of 47 checks failed

- **Timestamp:** 2026-12-02T16:11:19Z to 16:18:46Z (the helper's whole run).
- **Commit:** run from `ba46318e` (archive of 3,258 committed files, sha256 `332f4c487ea61d72...`). This entry is committed with the manifest.
- **Result:** the probe completed all 12 rounds and wrote its report. **41 of 47 checks passed. The 6 that failed are all `engine_took_the_keys`.** By the tolerances set before the run the gate is not passed. Both jobs are ended; `hf jobs ls` is empty. Not retried.

**Before the run, at no GPU cost**

- Commit `ba46318e` added `push_seconds`, `mean_push_seconds`, the three `_all` move statistics and one log line per finished round.
- `python -m modal run scripts/edgethink/modal_gate12.py::check_e4b_push_meta` (run `20261202T161006Z_push_meta`, CPU, 39.7 s, under a cent): Halo's own `sync_weights_to_client` over the wrapped model built on the meta device. 1,106 tensors emitted for 1,106 parameters, none renamed by Halo's forwarder, all 258 wrapped weights emitted under their module names with their shapes, and a `SnappingSender` snapped each exactly once. This is the path the first run never reached.

**Command**

```
python scripts/edgethink/hf_jobs_probe_sync.py --bucket johannn05/edgethink-runs --flavor-vllm h200 --flavor-trainer h200 --timeout 30m --submit --wait -- --perturb-scale 0.08 2>&1 | tee logs/hf_probe_sync_run_2.log
```

**Jobs** (namespace `johannn05`, network group `edgethink-gate2`, ring-fence bucket 55)

| Job | Id | Flavor | Started (UTC) | Ended (UTC) | Running | Final stage | Est. cost at $5.00/h |
|---|---|---|---|---|---|---|---|
| `edgethink-gate2-vllm` | `6b10434d2568543f63dd4796` | `h200` | 16:12:02 | 16:18:24 (server shutdown in its log) | 381 s | CANCELED, by the helper | $0.53 |
| `edgethink-gate2-trainer` | `6b1043502568543f63dd47a1` | `h200` | 16:12:07 | 16:18:17 | 369 s (`durations.running_secs`) | ERROR, exit 1: the probe reported failed checks | $0.51 |

750 H200 seconds, about $1.04. With the first run, $1.77 of the $10.00 of credit. Hugging Face prices by the minute; its bill is authoritative. Saved, local only: `logs/hf_probe_sync_run_2.log`, `logs/hf_probe_sync_attempt2_{vllm.log,trainer.log,jobs.json,report.json}` (the same files under their usual names too), and the first run's as `logs/hf_probe_sync_attempt1_*`. The report is also at `hf://buckets/johannn05/edgethink-runs/gate2/probe_sync.json`.

Timeline of the trainer job: row built and checked from the tokenizer at 16:12:24 (600 tokens, 11 distinct, 44 control-row tokens); server alias resolved at the first lookup; server API up at 16:15:50; first push at 16:16:08; report written at 16:18:09.

**Pushes**

Each push sends the whole model: 1,106 tensors, of which 258 snapped to W3. **Mean 4.557 s a push** over NCCL sockets (first 6.3 s, the rest 3.9 to 4.7 s), 54.7 s for the 12. The server logged 12 each of `/pause`, `/start_weight_update`, `/finish_weight_update`, `/resume` and `/reset_prefix_cache`, and 144 `/update_weights`, all 200.

**All 12 rounds** (`--perturb-scale 0.08`, row of 600 tokens, log-probs in nats; "confident" is a position the trainer scores above -1.0; "ratio" is delta mismatch over trainer move, which the keys check requires to be at most 0.5)

| Round | Push s | Snapped | Confident | Parity mean | Parity max | Parity all mean | Unseen row mean | Stale | Reset | Trainer move | Engine move | Delta mismatch | Ratio | Trainer move all | Engine move all | Delta mismatch all | Ratio all | Keys check |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `initial` | 6.3 | 258 | 508 | 0.018 | 0.6258 | 0.06217 | 0.01232 | no | reset | - | - | - | - | - | - | - | - | - |
| `cycle1_attention` | 3.9 | 258 | 517 | 0.0186 | 0.7198 | 0.05853 | 0.0197 | no | reset | 0.0629 | 0.06404 | 0.02491 | 0.40 | 0.6206 | 0.6054 | 0.09486 | 0.15 | pass |
| `cycle2_mlp` | 3.9 | 258 | 501 | 0.01995 | 1.358 | 0.07956 | 0.01911 | no | reset | 0.05998 | 0.07366 | 0.03075 | 0.51 | 0.6418 | 0.6189 | 0.1161 | 0.18 | FAIL |
| `cycle3_all` | 4.3 | 258 | 547 | 0.01569 | 0.625 | 0.04825 | 0.007646 | no | reset | 0.05494 | 0.06527 | 0.02972 | 0.54 | 0.6 | 0.5898 | 0.1109 | 0.18 | FAIL |
| `keys_q_proj` | 4.6 | 258 | 551 | 0.008353 | 0.4405 | 0.03257 | 0.007923 | no | reset | 0.02579 | 0.02718 | 0.01757 | 0.68 | 0.1935 | 0.2019 | 0.06551 | 0.34 | FAIL |
| `keys_k_proj` | 4.7 | 258 | 557 | 0.009851 | 0.4134 | 0.02259 | 0.03629 | no | reset | 0.02936 | 0.02865 | 0.01211 | 0.41 | 0.1813 | 0.1734 | 0.03636 | 0.20 | pass |
| `keys_v_proj` | 4.5 | 258 | 554 | 0.01381 | 0.6484 | 0.04646 | 0.01317 | no | reset | 0.04369 | 0.04458 | 0.0172 | 0.39 | 0.2805 | 0.278 | 0.05741 | 0.20 | pass |
| `keys_o_proj` | 4.5 | 258 | 526 | 0.02845 | 3.27 | 0.08022 | 0.03384 | no | reset | 0.05789 | 0.06688 | 0.03204 | 0.55 | 0.3678 | 0.3888 | 0.108 | 0.29 | FAIL |
| `keys_gate_proj` | 4.6 | 258 | 547 | 0.02551 | 1.46 | 0.06503 | 0.0132 | no | reset | 0.04999 | 0.05901 | 0.04162 | 0.83 | 0.2876 | 0.3276 | 0.1206 | 0.42 | FAIL |
| `keys_up_proj` | 4.4 | 258 | 547 | 0.009575 | 0.4417 | 0.03081 | 0.01883 | no | reset | 0.04409 | 0.05348 | 0.02967 | 0.67 | 0.2887 | 0.281 | 0.08156 | 0.28 | FAIL |
| `keys_down_proj` | 4.5 | 258 | 557 | 0.01634 | 1.825 | 0.04117 | 0.02703 | no | reset | 0.03952 | 0.04319 | 0.01871 | 0.47 | 0.2928 | 0.2913 | 0.06334 | 0.22 | pass |
| `restore` | 4.4 | 258 | 508 | 0.018 | 0.6258 | 0.06217 | 0.02707 | no | reset | 0.08037 | 0.07194 | 0.02674 | 0.33 | 0.538 | 0.5056 | 0.09076 | 0.17 | pass |

**Reading the table**

- **Snapping:** 258 of 258 in every round.
- **Parity at confident positions:** mean 0.0084 to 0.0285 nats in every round, against a tolerance of 0.15: between 5 and 18 times inside it. On the row the engine had never seen it is 0.0076 to 0.036.
- **Against Halo's own bound.** Halo's engine preflight (`engine_preflight.py`, `_PROMPT_LOGPROB_TOLERANCE_NATS = 2.0` at positions above `_PROMPT_LOGPROB_CONFIDENT = -1.0`) bounds the largest single-position gap between two scorings by the engine. Ours is a different comparison, trainer against engine, so the two are not the same test. Measured the same way, the largest single-position gap is under 2.0 nats in 11 of 12 rounds (0.41 to 1.82) and 3.27 nats at one position of `keys_o_proj`. In the unperturbed state (`initial`, `restore`) it is 0.63.
- **Prefix cache:** not stale in any round; the row scored before a push is answered as well after it as a row never seen. The server's `/reset_prefix_cache` route exists and answered every time; the reset changed nothing that the push had not already cleared.
- **Did the engine take the keys.** In every round the engine's log-probs moved by about what the trainer's moved (ratio of the two means 0.90 to 1.23 at confident positions, 0.94 to 1.14 over all). After the first push the engine agrees with the trainer's W3 forward to 0.018 nats, which it could not if it still held the BF16 weights. The `restore` round's parity figures are the `initial` round's to every printed digit (0.018, 0.6258, 0.06217, 1.367), so the engine returned to its first state after eleven changes. No kind's round shows an engine that stood still: the signature of a dropped key (`engine_move` of zero, parity worse from then on) appears nowhere.
- **Why 6 checks failed.** The check asks that the mean absolute difference between the two moves be at most half the trainer's mean move, at confident positions. At this perturbation scale the trainer moves 0.026 to 0.080 nats there, and the two implementations disagree by 0.008 to 0.028 nats on any one scoring, so the difference of two noisy differences is 0.012 to 0.042: a ratio of 0.33 to 0.83, over 0.5 in 6 rounds. Over all positions the moves are 0.18 to 0.64 nats and the ratio is 0.15 to 0.42, under 0.5 in all 11 rounds. The lower scale was chosen to keep confident positions alive, which it did (501 to 557 of 599), and it shrank the signal the keys check measures.

**The tolerance was set before the run and is not changed here.** Read strictly, Gate 2 is not passed. Read on what was measured, the engine took every push and every kind of key. A run at the default scale of 0.25 would test the same check with three times the signal; it needs approval and would cost about $1.

**Server warnings on every push** (no error, no failed request)

```
(EngineCore) WARNING [layerwise.py:266] Gemma4ClippableLinear: Failed to load weights        232 a push
(EngineCore) WARNING [layerwise.py:266] Gemma4DecoderLayer: Failed to load weights            42 a push
(EngineCore) WARNING [layerwise.py:266] Gemma4Model / Gemma4SelfDecoderLayers / ParallelLMHead / RotaryEmbedding /
    Gemma4RotaryEmbedding / Gemma4VisionRotaryEmbedding / Gemma4AudioRelPositionalEncoding     1 each a push
```

What these leave unloaded is not established: vLLM's source was not read. The clippable linears belong to the non-text towers, and the LM head is tied to the embedding, which the push does send; neither is trained here. The text log-probs follow the pushed decoder weights, so the 258 trained tensors do load. The state of the vision and audio towers on the server after a push is unverified. This is plausibly what Halo's refusal means by a dense sync that "has not been validated".

**Other observations**

- Server start: model loaded in 25.0 s at 15.2 GiB; API up about 3 min 47 s after the job started, most of it CUDA-graph capture and kernel compilation.
- The server compiled `FlashAttentionForwardSm90` and a Triton top-k kernel at the first requests ("JIT compilation during inference"): a one-time latency spike.
- NCCL falls back to sockets on both sides (the OFI/RDMA plugin does not initialize on these nodes).

**Changes in this commit**

- `configs/edgethink/precision_manifest.json`: `gate12.probe_sync` (both attempts, job ids, times, the 12 rounds, the summary and the reading above), `gate12.check_push`, the evidence under `paths.path_a` and the recommendation. `paths.locked` and `optimizer.backend` stay null.
- `docs/RUN_LOG.md`: two ledger rows and this entry.

**Tests:** `python -m pytest tests/edgethink/ -v` 337 passed, 2 skipped. `gate12_probe.py check-env`: 13 passed, 1 failed (`whitehalo` not installed on this machine), 1 skipped.

**Recommendation for the Path Lock** (`paths.locked` and `optimizer.backend` left null for sign-off)

- **Path B.** The run answers the technical question in Path A's favour: vLLM takes dense Gemma 4 keys from Halo's client and follows snapped W3 weights to 0.02 nats, at 4.6 s a push. Three things still stand against locking it. Its gate did not pass as specified. Halo's online trainer has never run with the two runtime patches (`enable_dense_gemma4_sync`, `install_snapping_weight_sync`), and its own preflight has not been met. And it needs a server beside the trainer for the whole run: Modal's recipes do not cover that, and two `h200` on Hugging Face Jobs cost $10 an hour against about $8 of remaining credit. Path B runs on one GPU with no server, on the platform the submission names. Path A is worth reopening if two-GPU compute is funded.
- **Halo's `AdamWBF16`** (BF16 moments) for runs through Halo's trainers, unchanged: no further patch, 39.7 GB peak reserved against 56.3 GB. A bit-exact resume under it is still to be shown.

**Open**

- Whether to accept Gate 2 on this evidence, rerun it at the default scale, or leave Path A closed.
- What vLLM's "Failed to load weights" warnings leave unloaded.
- The training launchers have still not run against Halo, on either path.

## Path lock, training mix, live smoke runs of both Halo trainers, and the Gate 3 baselines (Modal H200)

- **Timestamp:** 2026-12-02, about 16:20Z to 19:55Z.
- **Commits:** `93f99132` (path lock, one prompt and one token sequence), `788c7668` (Modal runner, two-phase evaluation), `c6baba7d`, `f1882093`, `f11e6e5f`, `20adf34a` (pools, mix, training template), `35885d8c` (loader and template fixes), `1778797d` (offline GRPO row fix), `722546f1` (baseline table). This entry is committed with the manifest.
- **Result:** Path B is locked and both of its trainers have taken two steps on the real model under Halo's `AdamWBF16`. The distillation run resumes bit for bit. The offline GRPO smoke run failed once, on a defect of ours in the dataset rows, and passed after the fix. The zero-shot W3 checkpoint scores near zero on all four suites, so every point the final model holds will have come from training.
- **Workspace:** every Modal call was preceded by `python -m modal profile current` (`johannabraham72`) and `hf jobs ls` (empty). No Hugging Face job was started. The sealed benchmarks were not read, uploaded or scored; `--sealed-ok` was never passed.

### 1. Path lock and prompt alignment

- `configs/edgethink/precision_manifest.json`: `paths.locked = path_b`, safety net `path_c`, optimizer `halo_adamw_bf16_bf16_moments` (`halo.optimizers.adamw_bf16.AdamWBF16`) for every run through a Halo trainer, signed off by the research lead on 2026-12-02. Path A stays documented as not passed: the second `probe-sync` run passed 41 of 47 checks at `--perturb-scale 0.08`, and Path A needs two GPUs with a co-located server.
- One math prompt everywhere: the problem, a blank line, `Put your final answer in \boxed{}.`, in the user message. No system prompt in any recipe.
- One token sequence everywhere. The hub chat template renders thinking off by default and Halo's RL template renders it on; with thinking on, the two write the same prompt tokens. Halo's loaders pass no `enable_thinking`, so training pins a template that defaults to thinking on. That template (`configs/edgethink/gemma4_edgethink_train.jinja`) is Halo's `gemma4-reasoning-effort.jinja` with one line changed: Halo writes a newline before `<channel|>` that Gemma 4 does not sample. With the change a stored completion renders back to exactly the tokens that were sampled. `tests/edgethink/test_gemma4_templates.py` checks the token ids with the real tokenizer.
- The math grader is locked to `sympy` (`evaluation.parsing.LOCKED_MATH_GRADER_BACKEND`); a non-toy evaluation refuses to start on another backend. Halo's image holds sympy 1.14.0; the scoring below ran on the workstation with 1.13.1.

### 2. Training mix `mix_75_25_v1`

Tracked: `manifests/training_mix_sha256.json` only. Data: `artifacts/training_mix/mix_75_25_v1/` (untracked), Volume `edgethink-runs:/datasets/mix_75_25_v1/`, private bucket `hf://buckets/johannn05/edgethink-runs/datasets/mix_75_25_v1/`.

| Category | Source (pinned revision, licence) | Rows | Supervised tokens | Share |
|---|---|---:|---:|---:|
| math | `train_math` problems answered by the BF16 teacher (see below) | 1,992 | 6,135,119 | 0.7550 |
| instruction following | `allenai/tulu-3-sft-personas-instruction-following@fe0c7d35` (ODC-BY) | 2,701 | 800,613 | 0.0985 |
| general QA | `HuggingFaceH4/ultrachat_200k@8049631c`, first two exchanges, math-like dialogues removed (MIT) | 1,213 | 636,718 | 0.0784 |
| tool calling | `NousResearch/hermes-function-calling-v1@dae3e1d2` (Apache-2.0) | 4,328 | 553,917 | 0.0682 |
| **total** | | **10,234** | **8,126,367** | math 0.7550, non-math 0.2450 |

- Tokens are counted with the real tokenizer on the rendered rows, assistant turns only, as Halo's distillation loader supervises them. The split is inside the 0.75 plus or minus 0.01 window.
- 13-gram deduplication against every evaluation split (MATH-500, AIME, `dev_math` and the three frozen retention suites): 0 rows removed, 0 overlaps left. The build fails if one is left.
- Tool-call mask validator on the rendered tokens of every tool row: 4,328 of 4,328 pass. 581 dialogues with parallel calls and 732 single-turn extraction dialogues were refused before the mix.
- Rendered length: median 460 tokens, 95th percentile 4,217, maximum 8,560; 554 rows are longer than 4,096 and 10 longer than 8,192 (Halo drops rows over `max_length`).
- **The math rows are teacher completions, generated here.** 2,060 of the 2,500 `train_math` problems carry no reference solution, so the BF16 teacher answered all 2,500 once through vLLM (two GPU runs, below). 2,351 completions finished inside 8,192 tokens and became rows; 149 hit the limit and were left out. The teacher's answer is correct on 54.7% of the kept rows; correctness was not used to filter. 2,224 of the 2,351 rows render back to exactly the sampled tokens; the other 127 differ in whitespace around the answer.

Limits of this version, for the research lead:

1. Every row is a thinking-on row. One pinned template cannot switch thinking per row, and the instruction-following pool is not split into on and off halves.
2. The mix holds 1,992 of the 2,351 math rows. The tool pool (554 k supervised tokens) is the smallest pool and bounds the non-math quarter.
3. A math row is supervised on a teacher answer that is wrong for 45% of the problems. The distillation loss is the teacher's distribution on those tokens either way.

### 3. Live smoke runs (one H200 each, Halo's `hopper-1.3.0` image)

**Check A, recipes.** `--job parse-recipes` (CPU, runs `20261202T172445Z` and `20261202T192439Z`): 4 of 4 recipes parse with Halo's own parser, no unknown key, `bf16_optimizer: true`.

**Check B, distillation** (`--job qad-smoke`, run `20261202T185737Z`, 298.0 s, 3 of 3 commands passed). `train_qad.py` in `halo_trainer` mode, 8 real rows of the mix, `max_length` 4,096, gradient checkpointing on.

| | |
|---|---|
| Trainer / optimizer | `DistributedTeacherDistillationTrainer` / `halo.optimizers.adamw_bf16.AdamWBF16` |
| Student | 258 wrapped linears, 3,890,216,960 trainable parameters, BF16 |
| Teacher | 0 wrapped linears, 0 trainable parameters, BF16 |
| Loss (forward KL, top-64) | 0.8269 at step 1, 0.4792 at step 2, finite |
| Gradients | finite and non-zero on 258 of 258 wrapped layers at both steps |
| Step time | 17.08 s for step 1 (includes the FlexAttention compile), 0.68 s for step 2 |
| Peak VRAM | 55.93 GB allocated, 56.22 GB reserved (52.09 / 52.36 GiB) |
| Resume | a fresh process and trainer from `checkpoint-1` took step 2 only: the same loss (0.47922757267951965) and a byte-identical `model.safetensors` |

**Check C, offline GRPO, first attempt** (`--job grpo-smoke`, run `20261202T190730Z`, failed after 66.3 s, before a model step). `TypeError: TextEncodeInput must be Union[TextInputSequence, Tuple[InputSequence, InputSequence]]` in Halo's `tokenize_offline_grpo_rows`. Cause, read from the log and reproduced on the workstation with `datasets` 5.0.1: one sampled completion had no thought, so its message had no `reasoning_content` key. `datasets` 5.0.1 types a column of objects with differing keys as free-form JSON (`List(List(Json))`). Halo's chat-template map writes a string into that column and keeps the type, which stores the string one character per element. The defect was ours: the rows. Not retried until fixed and checked on a CPU.

Fix (`1778797d`), all outside `halo/`:

- every completion message carries `role`, `content` and `reasoning_content` (`None` without a thought, which the template renders as no channel); anything else is refused before the file is written;
- `dataset_num_proc: 1` is required for Path B. Reading the failing path showed that Halo computes the advantages inside its tokenization map, which ran with three worker processes. The launcher's call counter cannot see a worker, and a worker started fresh would import Halo's own per-group function;
- before the first step of every Path B run the launcher now compares the `advantage` column of the trainer's datasets with the batch-scaled values and stops on a difference;
- `--job grpo-preflight` runs Halo's own `render_offline_grpo_row` and `tokenize_offline_grpo_rows` on a CPU in Halo's image, with no model (run `20261202T192213Z`, 76.3 s): columns typed as text, 12 of 12 completions render back to the sampled text, 12 of 12 advantages batch-scaled;
- the smoke fixture keeps the 3 of 4 sampled groups whose rewards differ. Halo drops a group of equal rewards and refuses a split that leaves empty, and the held-out split of four groups is one group.

**Check C, offline GRPO** (`--job grpo-smoke`, run `20261202T192649Z`, 110.7 s, passed). `train_grpo.py --arm flagship --path b`, 3 groups of 4 completions (8 training rows, 4 held out), `kl_beta` 0.02, `use_chunked_grpo_logprobs: true`, completions cut at 4,096 tokens.

| | |
|---|---|
| Trainer / optimizer | `OfflineGRPOTrainer` / `halo.optimizers.adamw_bf16.AdamWBF16` |
| Student | 258 wrapped linears, BF16 |
| Reference | the policy's own run-start log-probs, swept once before training (8 + 4 rows); Halo holds no second model in this mode |
| Advantages | `BatchScaledGroupAdvantages`, 3 calls in the launcher's process, divisor 0.4768 (batch standard deviation 0.4767); 12 of 12 rows in the trainer's datasets carry the batch-scaled values |
| Loss | 0.4400 at step 1, 0.3553 at step 2, finite |
| Gradients | finite and non-zero on 258 of 258 wrapped layers at both steps |
| Step time | 15.71 s for step 1 (includes the compile), 0.60 s for step 2 |
| Peak VRAM | 67.84 GB allocated, 68.98 GB reserved (63.18 / 64.24 GiB) |

Read with care: the two steps saw two different rows, so the two losses are not a trend. One observation to follow up on the recovered checkpoint: at step 2 the policy's mean log-prob on its row was -1.13 against a stored reference of -0.86 (Halo's `kl_mean` 0.31), after a single update at learning rate 1e-6. One row of an unrecovered student is not a measurement of drift.

**Memory.** Both runs fit an 80 GB H100 at these lengths (56.2 GB and 69.0 GB reserved). The recipes train at `max_length` 8,192 and `max_completion_length` 8,192, which was not measured; the GRPO run leaves 11 GB of an H100 at half that length.

### 4. Gate 3 baselines: BF16 teacher against the zero-shot W3 checkpoint

- **Export** (`--job export-ptq`, CPU, 249.2 s): `google/gemma-4-E4B-it@4ecc2ba6` loaded through Halo, 258 decoder linears wrapped and snapped to the symmetric 7-level grid (group size 128), saved as BF16 to `edgethink-runs:/checkpoints/w3_ptq_g128/`. 258 of 258 layers exactly on the grid, 0 manifest violations, parameter names unchanged, 15.88 GB of weights, with `config.json`, the tokenizer and processor files, the chat template, `edgethink_quantizer.json` and `export_report.json`.
- **Generation**: vLLM 0.32.0 (`--max-model-len 16384 --gpu-memory-utilization 0.85`), 710 prompts rendered on the workstation with the hub template and `enable_thinking` passed explicitly, `max_new_tokens` 8,192, temperature 1.0, top-p 0.95, top-k 64, seed 0. The server's prompt token count equals the local one on 710 of 710 prompts for both checkpoints.

| Checkpoint | Run | Server ready | Generation | Tokens | Throughput | H200 seconds |
|---|---|---:|---:|---:|---:|---:|
| BF16 | `20261202T193718Z` | 230.5 s | 149.1 s | 1,051,936 | 7,055 tok/s | 390.1 |
| W3 PTQ g=128 | `20261202T194237Z` | 286.7 s | 210.2 s | 1,440,853 | 6,854 tok/s | 507.5 |

- **Scoring**: on the workstation, `run_retention_eval.py --completions-from`, grader `sympy`. Table by `scripts/edgethink/gate3_baseline_report.py`; full report `logs/gate3_baselines_20261202.json`, per-item predictions under `artifacts/gate3_baselines/` and `edgethink-runs:/gate3_baselines/`.

| Suite (n) | Metric | BF16 | W3 PTQ | W3 - BF16 (95% CI) | Relative |
|---|---|---:|---:|---:|---:|
| dev_math (150) | accuracy | 52.7 | 0.0 | -52.7 (-60.7, -44.7) | 0.000 |
| | valid format | 82.0 | 0.7 | -81.3 | |
| IFEval (160) | prompt-level, overall | 79.4 | 22.5 | -56.9 (-65.0, -48.8) | 0.283 |
| | thinking on (80) | 78.8 | 8.8 | -70.0 | |
| | thinking off (80) | 80.0 | 36.2 | -43.8 | |
| MMLU-Pro non-math (240) | accuracy | 66.2 | 0.4 | -65.8 (-71.7, -59.6) | 0.006 |
| BFCL (160) | overall | 83.1 | 10.0 | -73.1 (-80.0, -65.6) | 0.120 |
| | call items (120) | 80.0 | 0.0 | -80.0 | |
| | irrelevance items (40) | 92.5 | 40.0 | -52.5 | |

Scores in percent. One sampling seed per checkpoint; the interval is a paired bootstrap over items (10,000 draws) and says nothing about seed-to-seed variation. Wilson 95% intervals of the BF16 scores: dev_math 44.7 to 60.5, IFEval 72.5 to 84.9, MMLU-Pro 60.1 to 71.9, BFCL 76.6 to 88.1.

| Suite | Mean completion tokens (BF16 / W3) | Hit the token limit | 8-gram repetition rate | Mean repeated 8-gram ratio | Thinking-mode compliance |
|---|---:|---:|---:|---:|---:|
| dev_math | 3,417 / 2,724 | 4.7% / 4.0% | 100.0% / 96.0% | 0.187 / 0.051 | 94.0% / 18.7% |
| IFEval | 575 / 1,168 | 0.0% / 7.5% | 38.8% / 36.9% | 0.016 / 0.048 | 93.1% / 72.5% |
| MMLU-Pro non-math | 1,630 / 2,042 | 0.0% / 8.8% | 90.4% / 68.8% | 0.086 / 0.069 | 99.6% / 25.0% |
| BFCL | 351 / 2,220 | 0.0% / 13.8% | 64.4% / 76.9% | 0.015 / 0.111 | 95.0% / 35.0% |

What the numbers say:

- **The zero-shot W3 checkpoint is not a usable model.** It answers two short prompts correctly ("42", "Paris") and loses the output format on anything longer: on dev_math 90 of 150 completions close the thought and never give a boxed answer, 53 never open a thought channel, 6 hit the limit while thinking, and 1 is well formed (and wrong). All four suites are far below the 0.95 retention floor. This is the starting point of distillation, as expected for 3 bits without training.
- **BF16 on dev_math: 79 of 150 correct, 123 of 150 well formed.** Of the 27 not well formed, 14 close the thought and give no boxed answer, 7 hit the token limit, and 6 answer without a thought channel. Five of those six carry a boxed answer and count as wrong under the frozen scorer, which requires the thinking mode it asked for. BF16 uses 6,488 tokens per correct answer.
- **The warm-start gate's repetition criterion does not separate the two.** `repetition_8gram_rate` is the share of completions in which some 8-gram occurs twice. The BF16 teacher scores 100% on dev_math and 90% on MMLU-Pro, because a long derivation restates its own formulas. The pre-registered criterion is `repetition_8gram_rate < 0.40`, which the teacher itself fails. The threshold was not changed. The mean repeated 8-gram ratio is listed beside it; it is also higher for the teacher on dev_math (0.187 against 0.051). **Decision needed from the research lead before Gate 4** on how that criterion is to be read.

### 5. GPU time and cost

H200 at $4.99 per hour, the rate on Modal's pricing page today (an older page of theirs lists $4.54). Seconds are those inside the function or sandbox; container start is not included. Modal's bill is authoritative.

| Job | Run | H200 seconds | Est. cost | Bucket |
|---|---|---:|---:|---|
| vLLM as a Modal function: 11 container starts, each failed on `import grpclib` | none | not known, bounded at 120 | at most $0.17 | 55 |
| Teacher generation for the math pool, first run (2,213 of 2,516, then the workstation lost its connection) | none | about 1,140 | $1.58 | 55 |
| Teacher generation, the remaining 303 | `20261202T181145Z` | 544.4 | $0.75 | 55 |
| Check B, distillation smoke | `20261202T185737Z` | 298.0 | $0.41 | 55 |
| Check C, first attempt (failed) | `20261202T190730Z` | 66.3 | $0.09 | 55 |
| Check C | `20261202T192649Z` | 110.7 | $0.15 | 55 |
| Gate 3, BF16 generation | `20261202T193718Z` | 390.1 | $0.54 | 30 |
| Gate 3, W3 PTQ generation | `20261202T194237Z` | 507.5 | $0.70 | 30 |
| **Total** | | **about 3,177 (0.88 GPU-hours)** | **about $4.39** | 55: $3.15, 30: $1.24 |

CPU containers (8 cores, 64 GiB): two `parse-recipes` runs (86.0 s, 78.1 s), `grpo-preflight` (76.3 s), `export-ptq` (249.2 s), and a `vllm-probe` sandbox (about 260 s, 8 GiB). Under $0.20 at Modal's list rates as I recall them; the GPU containers also reserve 64 GiB of host memory, which Modal bills separately (roughly $0.45 over 0.88 hours at the same recalled rate). Neither figure was checked against the bill. The two Gate 3 generations cost $1.24, inside the $3 to $5 target.

### 6. Failures and what they changed

1. **vLLM as a Modal function.** Modal's function runtime does not start in Halo's vLLM image, whose Python holds none of the Modal client's dependencies. The container crash-looped 11 times before the local process was stopped. Generation now runs in a Modal Sandbox under the image's own `python3`; `--job vllm-probe` checks the image without a GPU.
2. **A tracked file edited during `modal run`.** Modal aborted the upload ("file was modified during build process"). No tracked file is edited while an upload is in progress.
3. **A dropped connection ended the first generation at 2,213 of 2,516.** The sandbox belonged to the ephemeral app of the `modal run`, which Modal stops when its client stops answering. Sandboxes now belong to a persistent app (`edgethink-sandboxes`); the remaining 303 prompts were generated in a second run and the two files joined.
4. **Offline GRPO rows** (section 3).
5. Found by reading before a GPU was used: `distill_loss: forward_kl` is not a value Halo accepts (`kl_divergence` is); Halo's distillation loader returns a four-field named tuple that the wrapper would have unpacked as a pair; a checkout with `core.autocrlf` would have handed Halo the template with CRLF line endings.

### 7. Verification

- `pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log`: 390 passed, 2 skipped (both need Halo importable).
- `python scripts/edgethink/gate12_probe.py check-env` on the workstation: 13 pass, 1 fail (`whitehalo_1_3_0`, not installed here), 1 skip, as before.
- No Modal container and no Hugging Face job is running. `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore` and `base_commit` are unchanged; `final_review` is false; nothing was pushed to `public`.

### 8. Open before training

1. The repetition criterion of the warm-start gate (section 4).
2. Whether `mix_75_25_v1` trains as it is, with every row thinking on, or a v2 with thinking-off rows comes first.
3. Peak memory at the full 8,192-token lengths, which decides between H100 and H200 for the training runs.

## Gate 4, Stage 4a: `mix_75_25_v2`, the 8,192-token memory check, and a 250-step QAD pilot that failed its go/no-go

- **Timestamp:** 2026-12-02, about 20:00Z to 22:10Z.
- **Commits:** `9a4a425f` (mix v2 and the thinking-off switch), `bdc20171` (Gate 4 amendment and evaluator), `fcad8d13` (recipe, staged run, memory check), `adb0624d` (sidecar ordering), `acc96383` (code comparison). This entry is committed with the manifest.
- **Result:** the pilot trained cleanly for 250 steps and stopped on a resumable checkpoint, and that checkpoint **fails the Stage 4a gate on four of five checks**. Stage 4b (the rest of the epoch) was not run, by the rule set before the pilot. **Gate 4 is not passed.** Nothing was retried.
- **Workspace:** every Modal call was preceded by `python -m modal profile current` (`johannabraham72`) and `hf jobs ls` (empty). No Hugging Face job was started. The sealed benchmarks were not read, uploaded or scored.

### 1. Rulings recorded

`configs/edgethink/precision_manifest.json` (`gate4_amendment`, `training_hardware`, `training_mix`) and `docs/COMPETITION_AMENDMENT_EDGETHINK.md` section 8. `docs/preregistration.md` is unchanged.

- `repetition_8gram_rate` (n=8, twice) is computed and reported as before and no longer decides Gate 4. The criteria are relative to the BF16 baseline: `dev_math` accuracy >= 44.8%, valid format >= 73.8%, truncation <= 9.7%, `mean_repeated_ngram_ratio` <= 0.237, `degenerate_loop_rate` <= 95.7%; IFEval >= 75.4%, MMLU-Pro non-math >= 62.9%, BFCL >= 79.0% (0.95 x 83.125% is 78.97%). The thresholds are computed from the scored BF16 run by `scripts/edgethink/gate4_health.py`.
- `degenerate_loop_rate` (an 8-gram at least 5 times or a 16-gram at least 3 times) was added beside the two existing repetition statistics. On the saved Gate 3 predictions:

| Suite | BF16 | Zero-shot W3 |
|---|---:|---:|
| dev_math | 90.7% (136 of 150) | 48.0% |
| IFEval | 5.6% | 13.1% |
| MMLU-Pro non-math | 45.0% | 24.6% |
| BFCL | 2.5% | 30.0% |

  **The new diagnostic is also near its ceiling for the teacher on `dev_math`**: 136 of 150 BF16 derivations restate a formula that often. The criterion built on it (<= 95.7%) constrains little. Implemented as ruled; not adjusted.
- Training hardware: one Modal H200 for Gate 4 and for Path B offline GRPO, at `max_length` 8,192.

### 2. `mix_75_25_v2` (CPU, no generation)

Tracked: `manifests/training_mix_sha256.json`. Data: `artifacts/training_mix/mix_75_25_v2/` (untracked), `edgethink-runs:/datasets/mix_75_25_v2/`, `hf://buckets/johannn05/edgethink-runs/datasets/mix_75_25_v2/` (private).

| Category | Rows | Thinking on / off (rows) | Supervised tokens | On / off (tokens) | Share |
|---|---:|---:|---:|---:|---:|
| math | 1,992 | 1,992 / 0 | 6,135,119 | all on | 0.7588 |
| instruction following | 2,667 | 1,303 / 1,364 | 780,135 | 390,219 / 389,916 | 0.0965 |
| general QA | 1,152 | 560 / 592 | 616,376 | 308,499 / 307,877 | 0.0762 |
| tool calling | 4,328 | 4,328 / 0 | 553,917 | all on | 0.0685 |
| **total** | **10,139** | 8,183 / 1,956 | **8,085,547** | | math 0.7588, non-math 0.2412 |

- Half of each of the two pools (4,500 of 9,000 rows) is marked thinking-off by seed 20261202 and row id; the mixer then takes half of each category's supervised tokens from each half.
- 13-gram deduplication against the six evaluation splits: 0 removed, 0 overlaps left. Tool mask validator: 4,328 of 4,328.
- **The switch.** A thinking-off row is stored with the system message `__EDGETHINK_NO_THINK__` in front. The pinned training template removes it and writes the row as the hub template does with `enable_thinking=False`. Nothing under `halo/` changed; the template is still generated from Halo's (now two documented changes).
- **Token-ID parity, real tokenizer** (`tests/edgethink/test_gemma4_templates.py`, and for every row of the mix in `finalize_training_mix.py`): all 1,956 thinking-off rows, rendered as Halo renders them (no `enable_thinking`), are token for token the hub rendering with `enable_thinking=False`; before every assistant answer the row equals `apply_chat_template(..., enable_thinking=False, add_generation_prompt=True)`. The 6,299 thinking-on rows without reasoning are identical to the hub's thinking-on rendering; the 1,884 rows with reasoning are identical up to their first thought (the hub writes a newline before `<channel|>` that the model does not sample). The assistant-turn mask supervises the answer and its `<turn|>` and nothing before the `<|turn>model\n` marker.
- **One sentence of the brief was not followed, on purpose.** It asked for each thinking-off model turn to open with `<|turn>model\n<|channel>thought\n<channel|>`. The hub template writes no empty channel when thinking is off (its prompt ends at `<|turn>model\n`), and the BF16 teacher samples none: 80 of 80 thinking-off IFEval completions start with the answer. An empty channel and "100% token-ID-identical to the hub" cannot both hold; the rows follow the hub, as the ruling says ("exact hub thinking-off rows").

### 3. Memory at 8,192 tokens (one H200, run `20261202T205843Z`, 214.8 s)

| | QAD (`DistributedTeacherDistillationTrainer`) | Path B (`OfflineGRPOTrainer`) |
|---|---:|---:|
| Rows | the mix's 8 longest rows that fit, 8,129 to 8,176 tokens | probe groups, completions of 8,030 to 8,192 tokens |
| Peak allocated | 57.37 GB | 67.02 GB |
| Peak reserved | 57.97 GB | 68.19 GB |
| First step (with compile) | 9.27 s | 5.37 s |
| Later steps, per row | 1.84 s | 0.44 s |
| Limit | 130 GB reserved: passed | 130 GB reserved: passed |

- The H200 reports 150.1 GB. Both trainers fit with more than half the card free; the one-epoch pilot below peaked at 65.06 GB reserved.
- The QAD half also took two of three planned steps through `--stop-at-step 2`, with an evaluation and a checkpoint after each: learning rates 2.0e-5 then 1.5e-5, the three-step cosine, so the staged stop leaves the schedule alone.
- The offline GRPO probe groups are **not training data**: each is one problem with its own long correct completion and three 8,192-token completions borrowed from other problems, because only one sample exists per problem. The file says so in every group.
- At the probe's second GRPO step all 258 gradients are exactly zero. That row has a negative advantage and a mean log-probability of -14.5 per token under the untrained W3 student; Halo clamps such tokens at `min_log_prob` = -3 and they carry no gradient. The pass still ran at full length, which is what the check measures.

### 4. Stage 4a: the pilot

Recipe `configs/edgethink/recipes/qad_w3_g128.yaml`: learning rate 2e-5, cosine, 60 warm-up steps, `max_grad_norm` 1.0, no weight decay, batch 1 with 8 accumulation steps, `max_length` 8,192, gradient checkpointing, Halo's `AdamWBF16`, forward KL on the teacher's top 64, held-out loss every 50 steps, checkpoints every 250.

- **First launch** (run `20261202T210424Z`, 31.9 s, no model loaded): Halo refused the output directory as not empty. Our launcher had written its quantizer sidecar there at launch; the smoke runs passed `overwrite_output_dir` and never met the check. Fixed in `adb0624d`: the sidecar is written once the model is loaded. `overwrite_output_dir` is still not set for a training run.
- **Pilot** (run `20261202T210948Z`, `--stop-at-step 250`, 1,328.1 s): 9,927 training rows (10 of 10,139 dropped as longer than 8,192 tokens), 202 held out, 1,241 optimizer steps planned. 258 wrapped linears, teacher unwrapped and frozen. Stopped on `checkpoint-250` (`edgethink-runs:/runs/qad_w3_g128_v2/checkpoint-250`, with optimizer, scheduler and RNG state). Learning rate at step 250: 1.876e-5, the full epoch's cosine, not a decay to zero. Median step 3.70 s; peak 62.78 GB allocated, 65.06 GB reserved.

| Step | Held-out loss | Mean training loss of the 50 steps ending here |
|---:|---:|---:|
| 1 | | 1.555 (the first step alone) |
| 50 | 0.3927 | 0.564 |
| 100 | 0.4206 | 0.428 |
| 150 | 0.3919 | 0.452 |
| 200 | 0.3906 | 0.410 |
| 250 | 0.3818 | 0.393 |

All 250 training losses and 5 held-out losses are finite. The loss fell from 1.56 to about 0.4 inside the first 35 steps, during warm-up, and has moved little since: the held-out loss at step 250 is 2.8% below step 50.

- **Export** (CPU, 219.2 s): `checkpoint-250` loaded by Halo's loader, 258 of 258 layers snapped exactly onto the W3 grid, 0 violations, written to `edgethink-runs:/checkpoints/qad_w3_g128_step250/` with the base model's configuration, tokenizer and chat template and the quantizer sidecar.
- **Evaluation** (vLLM on one H200, run `20261202T213837Z`, 497.1 s): 710 of 710 prompts, 1,749,590 tokens at 7,450 tok/s, 0 prompt-token mismatches, 98 completions at the token limit. Scored on the workstation, grader `sympy`.

| Suite | Quantity | BF16 | W3 PTQ | QAD step 250 | QAD epoch 1 |
|---|---|---:|---:|---:|---|
| dev_math (150) | accuracy, % | 52.7 | 0.0 | 10.0 | not run |
| | valid format, % | 82.0 | 0.7 | 42.0 | |
| | mean completion tokens | 3,417 | 2,724 | 5,269 | |
| | tokens per correct answer | 6,488 | inf | 52,688 | |
| | hit the token limit, % | 4.7 | 4.0 | 36.0 | |
| | `repetition_8gram_rate`, % | 100.0 | 96.0 | 100.0 | |
| | `mean_repeated_ngram_ratio` | 0.187 | 0.051 | 0.176 | |
| | `degenerate_loop_rate`, % | 90.7 | 48.0 | 95.3 | |
| IFEval (160) | overall, % | 79.4 | 22.5 | 23.8 | not run |
| | thinking on (80), % | 78.8 | 8.8 | 11.2 | |
| | thinking off (80), % | 80.0 | 36.2 | 36.2 | |
| MMLU-Pro non-math (240) | accuracy, % | 66.2 | 0.4 | 17.9 | not run |
| BFCL (160) | overall, % | 83.1 | 10.0 | 1.2 | not run |
| | call items (120), % | 80.0 | 0.0 | 0.0 | |
| | irrelevance items (40), % | 92.5 | 40.0 | 5.0 | |

One sampling seed per checkpoint.

**Stage 4a go/no-go** (`scripts/edgethink/gate4_health.py`, `logs/gate4_stage4a_20261202.json`):

| Check | Value | Result |
|---|---|---|
| Every training and held-out loss finite | 250 and 5 | PASS |
| Held-out loss at step 250 at least 5% below step 50 | 0.3927 to 0.3818, 2.8% | FAIL |
| dev_math >= 20% | 10.0% | FAIL |
| IFEval >= 55% | 23.8% | FAIL |
| BFCL >= 50% | 1.2% | FAIL |

**NO-GO.** The 5% is my reading of "decreased meaningfully", fixed in the evaluator and the manifest before the pilot ran; the three score checks fail by wide margins whatever that number is.

**Gate 4 criteria for the step-250 checkpoint** (for the record; it is a pilot checkpoint, not a candidate):

| Criterion | Value | Needs | Result |
|---|---:|---:|---|
| dev_math accuracy | 10.0% | >= 44.8% | FAIL |
| dev_math valid format | 42.0% | >= 73.8% | FAIL |
| dev_math truncation | 36.0% | <= 9.7% | FAIL |
| dev_math mean repeated 8-gram ratio | 0.176 | <= 0.237 | PASS |
| dev_math degenerate-loop rate | 95.3% | <= 95.7% | PASS |
| IFEval | 23.8% | >= 75.4% | FAIL |
| MMLU-Pro non-math | 17.9% | >= 62.9% | FAIL |
| BFCL | 1.2% | >= 79.0% | FAIL |

Pre-registered `repetition_8gram_rate`: 100.0% against < 40% (BF16: 100.0%), reported unchanged.

### 5. Diagnostics for the next decision

**a. The grid barely moved.** `compare_w3_codes.py` (CPU, 50.1 s) read the zero-shot export and the step-250 export back into codes: **1.61% of the 3,890,216,960 codes differ** (62.5 million), all but 1,298 of them by one level. Per layer 0.87% to 2.15%. 67.2% of the per-group scales changed. After 250 steps at up to 2e-5, 98.4% of the weights hold the code that post-training quantization gave them; the drop in loss came from the scales and that 1.6%.

**b. The student opens a thought channel and cannot continue it where the mix has no thoughts.** Counted on the saved completions (thinking-on prompts):

| Suite | Completions that open the thought channel twice in a row: BF16 | W3 PTQ | QAD step 250 |
|---|---:|---:|---:|
| BFCL (160) | 0 | 23 | 113 |
| IFEval, thinking on (80) | 0 | 4 | 22 |
| MMLU-Pro non-math (240) | 0 | 2 | 23 |
| dev_math (150) | 0 | 3 | 0 |

On BFCL the step-250 student writes `<|channel>thought\n` several times and then a well-formed call, for example `<|channel>thought\n<|channel>thought\n<|tool_call>call:ride_hailing.get_rides{destination:<|"|>Philadelphia<|"|>,max_cost:50,source:<|"|>New York<|"|>}<tool_call|>`: 82 of 120 call items contain a tool-call token, and the scorer finds the thinking mode it asked for in 3 of 160. The BF16 teacher opens and closes a thought on 152 of 160 of these prompts.

The mix explains the shape of it. All 4,328 tool rows, and the 1,863 thinking-on instruction-following and general-QA rows, are rendered with thinking on and carry no thought: the dataset answer follows `<|turn>model\n` directly. The teacher's distribution at that position says "open a thought", so the student is taught to open one; the tokens that would follow an opened thought in those contexts are in no row. In `dev_math`, where the rows are the teacher's own completions with their thoughts, the student opens the channel once on 146 of 150 prompts and closes it on 106. This is a reading of the counts, not a tested cause. If it holds, a higher learning rate alone does not fix BFCL or thinking-on IFEval: those rows need either a thinking-off rendering or thoughts sampled from the teacher.

**c. dev_math fails by running long.** 54 of 150 completions hit the 8,192-token limit (38 while still thinking), 25 close the thought and give no boxed answer, 48 are well formed and wrong, 15 are right. Mean length is 5,269 tokens against the teacher's 3,417.

**d. Thinking off is unchanged.** IFEval with thinking off is 36.2% for the zero-shot checkpoint and 36.2% at step 250.

### 6. GPU time and cost

H200 at $4.99 per hour (Modal's pricing page; an older page lists $4.54). Seconds inside the function or sandbox. Modal's bill is authoritative.

| Job | Run | H200 seconds | Est. cost | Bucket |
|---|---|---:|---:|---|
| Memory check at 8,192 tokens, both trainers | `20261202T205843Z` | 214.8 | $0.30 | 55 |
| Stage 4a, first launch (stopped at Halo's output-directory check) | `20261202T210424Z` | 31.9 | $0.04 | 55 |
| Stage 4a, 250-step pilot | `20261202T210948Z` | 1,328.1 | $1.84 | 55 |
| Evaluation of the step-250 checkpoint (vLLM) | `20261202T213837Z` | 497.1 | $0.69 | 30 |
| **Total** | | **2,071.9 (0.58 GPU-hours)** | **about $2.87** | 55: $2.18, 30: $0.69 |

CPU containers: `parse-recipes` (97.5 s), `export-ckpt` (219.2 s), `compare-codes` (50.1 s); under $0.15 at the list rates as I recall them, unverified. Stage 4b, its export and its evaluation were not run and cost nothing. Estimated Modal spend to date is about $7.65 of GPU time plus an unverified $1 to $2 of CPU and host memory, which leaves roughly $190 of the $200.

### 7. Verification

- `pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log`: 408 passed, 2 skipped (both need Halo importable).
- `python scripts/edgethink/gate12_probe.py check-env` on the workstation: 13 pass, 1 fail (`whitehalo_1_3_0`, not installed here), 1 skip, as before.
- No Modal container and no Hugging Face job is running. `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore` and `base_commit` are unchanged; `final_review` is false; nothing was pushed to `public`. `paths.path_c` carries no new evidence: Gate 4 did not pass.

### 8. For the research lead

1. **The learning rate.** At 2e-5 the held-out loss is flat from step 50 to step 250 and 1.6% of the codes have moved. That argues for more movement (3e-5 or above, or more steps at the peak), not less; it does not show that the plateau is a learning-rate effect.
2. **The thinking-on rows without thoughts** (5b). Rendering the tool rows and the reasoning-free instruction-following and general-QA rows thinking-off is a CPU rebuild; giving them teacher thoughts is a GPU generation of the order of the math pool's ($2 to $3).
3. `checkpoint-250` is kept on the Volume and resumes the same schedule. Resuming it at another learning rate is not a resume of this run: the scheduler state is in the checkpoint.
4. The `degenerate_loop_rate` criterion is close to vacuous for `dev_math` (section 1).

## Gate 4 on `mix_75_25_v3`: on-policy pools, token-pooled micro-batches, and a learning-rate sweep with no eligible arm

- **Timestamp:** 2026-12-02 22:20Z to 2026-12-03 00:10Z.
- **Commits:** `d34c45fd` (mix v3 and the on-policy pools), `ca0f0307` (sweep tooling and the v3 gate). This entry is committed with the manifest and the recipe.
- **Result:** `mix_75_25_v3` is built and every row is a teacher completion in its own thinking mode. The three-arm sweep **found no eligible learning rate: the held-out loss at step 100 is 0.53, 0.86 and 1.30 at 6e-5, 1.5e-4 and 3e-4, against a required 0.25, and it rises with the learning rate.** By the rule set before the arms ran this is a hard stop. Task 3 (resume to step 250, the gate, the rest of the epoch) was not run. **Gate 4 is not passed.** Nothing was retried.
- **Workspace:** every Modal call was preceded by `python -m modal profile current` (`johannabraham72`) and `hf jobs ls` (empty). No Hugging Face job was started. The sealed benchmarks were not read, uploaded or scored. No checkpoint was evaluated on the suites in this prompt.

### 1. `mix_75_25_v3`

Tracked: `manifests/training_mix_sha256.json`. Data: `artifacts/training_mix/mix_75_25_v3/` (untracked), `edgethink-runs:/datasets/mix_75_25_v3/`, `hf://buckets/johannn05/edgethink-runs/datasets/mix_75_25_v3/` (private).

**Generation** (vLLM 0.32.0 in a Modal Sandbox, one H200, run `20261202T222858Z`): stock BF16 `google/gemma-4-E4B-it@4ecc2ba6`, temperature 1.0, top-p 0.95, top-k 64, `max_new_tokens` 4,096. 9,244 prompts, the first user turn of rows of the deduplicated pools, each used once: 9,244 of 9,244 answered, 5,004,301 tokens at 10,393 tok/s, 14 at the token limit, 0 prompt-token mismatches, 746.0 s.

| Pool | Thinking | Prompts | Kept | Left out |
|---|---|---:|---:|---|
| instruction following (`tulu-3-sft-personas-instruction-following`) | on | 1,200 | 1,077 | 60 without a thought, 63 not their sampled tokens |
| | off | 1,600 | 1,531 | 69 not their sampled tokens |
| general QA (`ultrachat_200k`, first turn) | on | 800 | 728 | 30 without a thought, 35 not their sampled tokens, 7 at the limit |
| | off | 1,200 | 1,152 | 41 not their sampled tokens, 7 at the limit |
| tool calling (`hermes-function-calling-v1`, first turn, tools declared) | on | 4,444 | 3,768 | 659 without a thought, 9 with parallel calls, 2 malformed, 6 not their sampled tokens |
| math (teacher rows of `mix_75_25_v1`) | on | 2,351 | 2,219 | 132 without a thought |

- A completion is kept only if it opens and closes exactly one non-empty thought (thinking on) or holds no channel token (thinking off), and if the row built from it, rendered as Halo renders it, is token for token the prompt plus the sampled tokens. "Not their sampled tokens" is mostly outer whitespace that the chat template trims.
- **Tool prompts: all 4,444 distinct first turns were sampled, not about 2,800.** A tool turn is about 280 tokens and 15% of them came back without a thought; 2,800 prompts would have left the pool short of its 7%.
- **One exception to the exact match, counted apart.** The teacher ends a turn that makes a tool call on `<eos>` (3,326 of the tool completions stop there); the chat template writes `<|tool_response>` after a call. 2,650 kept tool rows are identical to their sampled tokens up to that last token. Nothing is predicted from the last token of a row, and the target after `<tool_call|>` is the teacher's own distribution, so these rows teach what the teacher does. 1,118 tool rows match exactly.

**The mix** (shares by supervised tokens, counted with the real tokenizer):

| Category | Rows | On / off (rows) | Supervised tokens | On / off (tokens) | Share |
|---|---:|---:|---:|---:|---:|
| math | 2,208 | 2,208 / 0 | 7,029,515 | all on | 0.7586 |
| instruction following | 1,719 | 537 / 1,182 | 894,262 | 446,810 / 447,452 | 0.0965 |
| general QA | 660 | 236 / 424 | 707,595 | 354,384 / 353,211 | 0.0764 |
| tool calling | 2,260 | 2,260 / 0 | 634,923 | all on | 0.0685 |
| **total** | **6,847** | 5,241 / 1,606 | **9,266,295** | | math 0.7586, non-math 0.2414 |

- **Thinking-on rows without a thought: 0** (the build refuses one). All 5,241 thinking-on rows are identical to the hub rendering up to their first thought.
- **Thinking-off rows: 1,606, each token for token the hub rendering with `enable_thinking=False`.**
- 13-gram deduplication against MATH-500, AIME 2024-2026, `dev_math` and the three frozen retention suites: 0 removed, 0 overlaps left.
- Tool mask check on the rendered tokens, single-turn form: 2,260 of 2,260 (1,577 rows end on their call, 683 are turns where the teacher chose not to call).
- Rendered length: median 682 tokens, 95th percentile 5,194, 10 rows over 8,192 (dropped by the trainer).

### 2. Micro-batches and the gradient's share of math

Halo's distillation loss is one mean over the supervised tokens of a micro-batch (`pooled_token_mean`), the padded micro-batch is forwarded whole, and micro-batches are averaged with equal weight. So rows weigh by their tokens inside a micro-batch and equally across micro-batches. `scripts/edgethink/gradient_share.py` shuffles the rows of v3 into micro-batches twenty times over (a simulation of random batching, not a measurement of a run):

| Rows per micro-batch | Math | Instruction | QA | Tools | Padded tokens per real token |
|---:|---:|---:|---:|---:|---:|
| 1 | 32.1% | 25.1% | 9.7% | 33.1% | 1.00 |
| 2 | 47.3% | 19.9% | 10.2% | 22.7% | 1.53 |
| 4 | 60.8% | 15.5% | 9.8% | 13.9% | 2.21 |
| 8 | 69.0% | 12.4% | 9.0% | 9.7% | 2.95 |
| (by tokens) | 75.9% | 9.7% | 7.6% | 6.9% | |

**Memory at 8,192 tokens** (one H200 of 150 GB, run `20261202T231752Z`, 203.3 s; a first launch ended in 0.2 s when our launcher refused the probe's `save_strategy: no`):

| Rows per micro-batch | Peak allocated | Peak reserved | Limit |
|---:|---:|---:|---|
| 2 | 59.75 GB | 60.64 GB | 125 GB: passed |
| 4 | 59.77 GB | 60.83 GB | 125 GB: passed |

A two-row micro-batch of 8,192-token rows takes 3.76 s, twice the one-row time: the cost follows the padded tokens. From the two measured lengths I estimated 4 rows at about 1.24 times the step time of 2 on this mix; the arms then ran at a median of 4.1 s per optimizer step and peaked at 72.0 GB reserved. **Chosen: 4 rows per micro-batch with 2 accumulation steps** (8 rows per optimizer step as before), which gives math about 61% of the gradient. That is still below its 76% of the tokens.

### 3. The learning-rate sweep

Three runs from the zero-shot W3 student, one H200 each, in parallel: `adam_beta2` 0.95, 20 warm-up steps, cosine over the full 838 steps, `max_grad_norm` 1.0, no weight decay, Halo's `AdamWBF16`, 6,701 training rows, 136 held out, held-out loss before the first step and every 25 steps, stopped on `checkpoint-100` by `--stop-at-step 100`. Each `checkpoint-100` was exported to the grid (258 of 258 layers) and compared with the zero-shot checkpoint by `compare_w3_codes.py`.

| Learning rate | Step 0 | Step 25 | Step 50 | Step 75 | Step 100 | Codes changed | Group scales changed | Mean training loss, steps 76-100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6.0e-05 | 1.1100 | 0.5350 | 0.5669 | 0.5616 | 0.5312 | 2.40% | 74.2% | 0.424 |
| 1.5e-04 | 1.1100 | 0.7784 | 0.8772 | 0.8848 | 0.8563 | 5.33% | 87.3% | 0.753 |
| 3.0e-04 | 1.1100 | 1.3502 | 1.4156 | 1.3822 | 1.2958 | 10.03% | 92.8% | 1.198 |

Rules, written in `scripts/edgethink/lr_sweep.py` before the arms ran: finite losses; a held-out loss that never rises more than 1% from one evaluation to the next; a training loss whose last 25 steps average at most 1.25 times steps 26-50; more than 3% of the codes changed; a held-out loss below 0.25 at step 100. The eligible arm with the lowest step-100 loss wins.

| Learning rate | Finite | Never rises > 1% | No divergence | > 3% codes changed | Step 100 < 0.25 | Eligible |
|---|---|---|---|---|---|---|
| 6.0e-05 | yes | no (+6.0% from step 25 to 50) | yes | no (2.40%) | no (0.531) | no |
| 1.5e-04 | yes | no (+12.7% from 25 to 50) | yes | yes | no (0.856) | no |
| 3.0e-04 | yes | no (+21.6% from 0 to 25) | yes | yes | no (1.296) | no |

**No winner: hard stop.** No training loss is non-finite and no step is a spike by the 3-times-median rule; the arms did not blow up, they settled at worse losses.

What the sweep shows, and what it does not:

- **More code movement went with a higher loss, at every step.** 2.4%, 5.3% and 10.0% of the codes changed, and the held-out loss at step 100 is 0.53, 0.86 and 1.30. At 3e-4 the student is worse than the untrained zero-shot checkpoint (1.30 against 1.11). In this range a higher learning rate does not help the student cross into better bins; it damages it.
- **The lowest arm is still the best and still flat.** At 6e-5 the loss falls to 0.535 by step 25 and is 0.531 at step 100. The v2 pilot at 2e-5 looked the same: a fast drop, then a plateau.
- **0.25 was not approached.** The best held-out loss anywhere in the sweep is 0.531.
- **The held-out loss weighs rows, the training loss weighs tokens.** Evaluation runs one row per batch, so each of the 136 held-out rows counts the same and a third of them are 280-token tool turns; the training loss is a token mean over 4-row micro-batches and is mostly math. They are not the same quantity (0.42 against 0.53 at 6e-5), and neither is comparable with the v2 pilot's 0.38, which was measured on other rows.
- **Not separated by this sweep:** the learning rate, `adam_beta2` (0.999 in the v2 pilot, 0.95 here) and the batching all changed since the v2 pilot, and no arm ran below 6e-5 on v3. Whether 2e-5 with these settings beats 6e-5 is not known.
- **The stutter fix is untested.** No v3 checkpoint was evaluated on the suites, because the full run did not start.

### 4. Comparison table

Nothing new was evaluated on the suites. The columns that exist:

| Suite | Quantity | BF16 | W3 PTQ | v2 step 250 | v3 step 250 | v3 epoch 1 |
|---|---|---:|---:|---:|---|---|
| dev_math (150) | accuracy, % | 52.7 | 0.0 | 10.0 | not run | not run |
| | valid format, % | 82.0 | 0.7 | 42.0 | | |
| | mean completion tokens | 3,417 | 2,724 | 5,269 | | |
| | tokens per correct answer | 6,488 | inf | 52,688 | | |
| | `repetition_8gram_rate`, % | 100.0 | 96.0 | 100.0 | | |
| | hit the token limit, % | 4.7 | 4.0 | 36.0 | | |
| | `mean_repeated_ngram_ratio` | 0.187 | 0.051 | 0.176 | | |
| | `degenerate_loop_rate`, % | 90.7 | 48.0 | 95.3 | | |
| IFEval (160) | overall, % | 79.4 | 22.5 | 23.8 | not run | not run |
| | thinking on / off, % | 78.8 / 80.0 | 8.8 / 36.2 | 11.2 / 36.2 | | |
| MMLU-Pro non-math (240) | accuracy, % | 66.2 | 0.4 | 17.9 | not run | not run |
| BFCL (160) | overall, % | 83.1 | 10.0 | 1.2 | not run | not run |
| | call / irrelevance, % | 80.0 / 92.5 | 0.0 / 40.0 | 0.0 / 5.0 | | |
| | thought opened twice in a row, of 160 | 0 | 23 | 113 | | |

Gate 4 status: **not passed.** v2 step 250 failed 6 of the 8 criteria (previous entry). No v3 checkpoint reached the gate.

### 5. GPU time and cost

H200 at $4.99 per hour. Seconds inside the function or sandbox. Modal's bill is authoritative.

| Job | Run | H200 seconds | Est. cost | Bucket |
|---|---|---:|---:|---|
| Teacher generation for the non-math pools | `20261202T222858Z` | 746.0 | $1.03 | 55 |
| Micro-batch memory probe (and a 0.2 s launch our launcher refused) | `20261202T231752Z` | 203.5 | $0.28 | 55 |
| Sweep arm 6e-5 | `sweep_lr6e-5` | 775.4 | $1.07 | 55 |
| Sweep arm 1.5e-4 | `sweep_lr1.5e-4` | 750.9 | $1.04 | 55 |
| Sweep arm 3e-4 | `sweep_lr3e-4` | 764.6 | $1.06 | 55 |
| **Total** | | **3,240.4 (0.90 GPU-hours)** | **about $4.49** | 55: $4.49, 30: $0 |

The sweep cost $3.18, above the $2.00 to $2.50 it was expected to: each arm also loads two models, evaluates five times and writes a 32 GB checkpoint. CPU containers: `parse-recipes` (100 s), three exports (241, 256 and 228 s) and three code comparisons (about 67 s each); roughly $0.25 at the list rates as I recall them, unverified. Estimated Modal GPU spend to date is about $12.1, plus an unverified $2 to $3 of CPU and host memory: roughly $185 of the $200 is left.

The Volume now holds about 210 GB of checkpoints: `checkpoint-250` of the v2 pilot, three `checkpoint-100` of 32 GB each, and five 16 GB exports. Nothing was deleted.

### 6. Verification

- `pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log`: 414 passed, 2 skipped (both need Halo importable).
- `python scripts/edgethink/gate12_probe.py check-env` on the workstation: 13 pass, 1 fail (`whitehalo_1_3_0`, not installed here), 1 skip, as before.
- No Modal container and no Hugging Face job is running. `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore` and `base_commit` are unchanged; `final_review` is false; nothing was pushed to `public`. `paths.path_c` carries no new evidence.

### 7. For the research lead

1. **The direction of the learning rate.** The sweep went up from 2e-5 and every step up was worse. The untested side is down: 6e-5 is the best of the three and 2e-5 was not run on v3. A sweep of, say, 1e-5, 2e-5 and 4e-5 costs about the same $3.
2. **Whether 0.25 is the right bar for this held-out loss.** It is a row-weighted mean dominated by short turns, and the untrained student starts at 1.11. No arm of either run has gone below 0.38 on its own held-out rows.
3. **`adam_beta2`.** 0.95 came in together with the higher rates; one arm at the v2 pilot's 0.999 would separate them.
4. **The plateau.** Both runs drop fast and then stop improving, at any rate tried. If that is what straight-through W3 distillation does here, a longer run at a low rate, not a faster one, is what would show recovery; the v2 pilot's `checkpoint-250` at 2e-5 is still the only checkpoint with suite scores.
5. **The losing arms' checkpoints** (about 145 GB) can be deleted once a direction is chosen.

## Gate 4 on `mix_75_25_v3`: downward sweep, one full epoch at 5e-6 through the cosine cooldown, and its evaluation

- **Timestamp:** 2026-12-03, 00:10Z to 02:15Z.
- **Commits:** `ff7c3ad4` (per-arm beta2, token-pooled held-out loss, the run guard, the downward rule), `d31e8c16` (the winner in the recipe). This entry is committed with the manifest.
- **Result:** the full epoch ran to the end of its schedule with every loss finite, and the held-out loss fell from 1.006 to 0.196. The checkpoint recovers BFCL to the teacher's level and no longer stutters, but **Gate 4 is not passed: 3 of 8 criteria** (BFCL and the two repetition criteria). `dev_math` is at 18.0% against a required 44.8%.
- **Workspace:** every Modal call was preceded by `python -m modal profile current` (`johannabraham72`) and `hf jobs ls` (empty). No Hugging Face job was started. The sealed benchmarks were not read, uploaded or scored. No run hit an out-of-memory error or a non-finite loss, and nothing was retried.

### 1. Volume cleanup

- Upward sweep (6e-5, 1.5e-4, 3e-4): the three `checkpoint-100` directories and the three step-100 exports were deleted, about 144 GB. Their logs, sidecars and JSON records are kept.
- Downward sweep: the `checkpoint-100` and step-100 export of the three losing arms were deleted once the winner was chosen, about 144 GB again.
- On the Volume now: the v2 pilot's `checkpoint-250`; `checkpoint-800` and `checkpoint-838` of the v3 run; the exports `w3_ptq_g128`, `qad_w3_g128_step250`, the winner's step-100 export and `qad_w3_g128_v3_epoch1`. About 160 GB.

### 2. Downward sweep

Four runs from the zero-shot W3 student in parallel, one H200 each: `mix_75_25_v3`, 4 rows per micro-batch with 2 accumulation steps, cosine over 838 steps with 30 warm-up steps, `max_grad_norm` 1.0, no weight decay, Halo's `AdamWBF16`, stopped on `checkpoint-100`. **The held-out loss is now a token mean over batches of 4 rows, as in training.** On that measure the untrained student scores 1.0064, not the row-weighted 1.11 of the upward sweep, and the two sweeps' numbers are not comparable.

| Learning rate / beta2 | Step 0 | Step 25 | Step 50 | Step 75 | Step 100 | Codes changed | Group scales changed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5.0e-06 / 0.999 | 1.0064 | 0.3895 | 0.3092 | 0.2791 | **0.2652** | 0.39% | 19.2% |
| 1.5e-05 / 0.999 | 1.0064 | 0.3290 | 0.2979 | 0.2800 | 0.2695 | 0.83% | 40.9% |
| 3.0e-05 / 0.999 | 1.0064 | 0.3257 | 0.3363 | 0.3279 | 0.3178 | 1.36% | 57.9% |
| 1.5e-05 / 0.95 | 1.0064 | 0.3301 | 0.2955 | 0.2763 | 0.2671 | 0.80% | 39.7% |

Mean training loss per quarter (steps 1-25, 26-50, 51-75, 76-100): 0.623, 0.358, 0.295, 0.273 at 5e-6; 0.519, 0.328, 0.291, 0.279 at 1.5e-5 / 0.999; 0.477, 0.356, 0.334, 0.327 at 3e-5; 0.522, 0.328, 0.290, 0.275 at 1.5e-5 / 0.95. No loss is non-finite and no step is a spike.

- **Rule** (`scripts/edgethink/lr_sweep.py --rules downward`, written before the arms ran): an arm qualifies with finite losses and a step-100 loss below its step-0 loss; the lowest step-100 loss wins; within 0.005, the least rise between evaluations from step 50 on, then the largest drop from step 50.
- All four qualify. 5e-6 is lowest; both arms at 1.5e-5 are within 0.005 of it; none rose after step 50; 5e-6 fell most from step 50 (0.044 against 0.028). **Winner: 5e-6 with beta2 0.999.**
- **beta2 at 1.5e-5:** 0.2695 with 0.999, 0.2671 with 0.95. The two curves are within 0.004 of each other at every evaluation. One run each: no difference that these runs can show.
- The lower the learning rate, the later the loss falls and the further it gets by step 100; 3e-5 is flat from step 25.

### 3. The full epoch

Resumed from the winner's `checkpoint-100` on one H200 (run `v3_epoch1`), guarded to stop on a non-finite loss or a held-out loss above 1.0064. It ran to step 838 without either. Learning rate 5.0e-6 at step 31, 2.84e-6 at step 400, 2.9e-8 at step 800, about 0 at step 838. Median step 4.03 s; peak 73.2 GB reserved.

| Step | Held-out loss | Mean training loss of the 100 steps ending here |
|---:|---:|---:|
| 0 | 1.0064 | |
| 100 | 0.2652 | 0.387 |
| 200 | 0.2358 | 0.253 |
| 300 | 0.2198 | 0.227 |
| 400 | 0.2121 | 0.209 |
| 500 | 0.2048 | 0.215 |
| 600 | 0.1989 | 0.215 |
| 700 | 0.1969 | 0.199 |
| 800 | 0.1962 | 0.198 |
| 838 | 0.1963 | 0.199 (steps 801-838) |

- 35 evaluations, each at most 1% above the one before; the lowest is 0.19623 at step 825.
- **The cooldown from step 400 to 838 took the held-out loss from 0.212 to 0.196**, and the last 140 steps moved it by 0.0006: it flattened as the learning rate reached zero. Whether it flattened because the rate ran out or because the student did is not something one schedule can show.
- **Intervals differ from the recipe.** The run evaluated every 25 steps and saved every 100, the arm's settings: on resume the trainer restores those from the checkpoint's trainer state, and the recipe's 200 and 400 did not apply. Training and the schedule are untouched. It cost about 20 minutes: 4,456 s against the 50 minutes planned. With `save_total_limit` 2 the checkpoints left are 800 and 838, both resumable.
- **Codes:** the epoch-1 export (258 of 258 layers on the grid) differs from the zero-shot checkpoint in **0.91% of its codes**, none by more than one level, and in 50.4% of its group scales.

### 4. Evaluation of the epoch-1 checkpoint

vLLM on one H200 (run `generate_v3_epoch1`): 710 of 710 prompts, 1,465,866 tokens at 7,420 tok/s, 0 prompt-token mismatches, 44 at the token limit, 434.2 s. Scored on the workstation, grader `sympy`. One sampling seed per checkpoint.

| Suite | Quantity | BF16 | W3 PTQ | v2 step 250 | v3 epoch 1 |
|---|---|---:|---:|---:|---:|
| dev_math (150) | accuracy, % | 52.7 | 0.0 | 10.0 | 18.0 |
| | valid format, % | 82.0 | 0.7 | 42.0 | 60.0 |
| | mean completion tokens | 3,417 | 2,724 | 5,269 | 5,001 |
| | tokens per correct answer | 6,488 | inf | 52,688 | 27,782 |
| | hit the token limit, % | 4.7 | 4.0 | 36.0 | 25.3 |
| | `repetition_8gram_rate`, % | 100.0 | 96.0 | 100.0 | 100.0 |
| | `mean_repeated_ngram_ratio` | 0.187 | 0.051 | 0.176 | 0.178 |
| | `degenerate_loop_rate`, % | 90.7 | 48.0 | 95.3 | 92.7 |
| IFEval (160) | overall, % | 79.4 | 22.5 | 23.8 | 63.7 |
| | thinking on (80), % | 78.8 | 8.8 | 11.2 | 65.0 |
| | thinking off (80), % | 80.0 | 36.2 | 36.2 | 62.5 |
| MMLU-Pro non-math (240) | accuracy, % | 66.2 | 0.4 | 17.9 | 38.3 |
| BFCL (160) | overall, % | 83.1 | 10.0 | 1.2 | 81.2 |
| | call items (120), % | 80.0 | 0.0 | 0.0 | 80.0 |
| | irrelevance items (40), % | 92.5 | 40.0 | 5.0 | 85.0 |
| Thought opened twice in a row | BFCL, of 160 | 0 | 23 | 113 | 0 |
| | IFEval, of 160 | 0 | 4 | 22 | 0 |
| | MMLU-Pro non-math, of 240 | 0 | 2 | 23 | 0 |
| | dev_math, of 150 | 0 | 3 | 0 | 0 |

**The stutter is gone: 0 of 710 completions open the thought channel twice in a row.** Thinking-mode compliance is 93% on BFCL, 96% on IFEval and 97% on MMLU-Pro (2%, 61% and 76% for the v2 pilot).

**Gate 4 criteria, v3 epoch 1** (`logs/gate4_v3_epoch1_20261203.json`):

| Criterion | Value | Needs | Result |
|---|---:|---:|---|
| dev_math accuracy | 18.0% | >= 44.8% | FAIL |
| dev_math valid format | 60.0% | >= 73.8% | FAIL |
| dev_math truncation | 25.3% | <= 9.7% | FAIL |
| dev_math mean repeated 8-gram ratio | 0.178 | <= 0.237 | PASS |
| dev_math degenerate-loop rate | 92.7% | <= 95.7% | PASS |
| IFEval | 63.7% | >= 75.4% | FAIL |
| MMLU-Pro non-math | 38.3% | >= 62.9% | FAIL |
| BFCL | 81.2% | >= 79.0% | PASS |

**Gate 4: not passed (3 of 8).** Pre-registered `repetition_8gram_rate`: 100.0% against < 40% (BF16: 100.0%), reported unchanged.

What the scores say:

- **Short, structured outputs recovered; long reasoning did not.** BFCL (mean 360 tokens) is within 2 points of the teacher. IFEval (587 tokens) is at 80% of the teacher. MMLU-Pro (2,351 tokens) is at 58%, and `dev_math` (5,001 tokens) at 34%.
- **dev_math still fails by running long.** Of 150: 27 right, 63 well formed and wrong, 38 at the 8,192-token limit (26 of them still thinking), 18 with a closed thought and no boxed answer, 4 without a thought. The student writes 5,001 tokens per problem where the teacher writes 3,417.
- **MMLU-Pro is mostly wrong answers, not broken format:** 95% of its completions are well formed.
- A held-out loss of 0.196 per token is small per step and compounds over thousands of sampled tokens; the suites order themselves by completion length.

### 5. GPU time and cost

H200 at $4.99 per hour. Seconds inside the function or sandbox. Modal's bill is authoritative.

| Job | Run | H200 seconds | Est. cost | Bucket |
|---|---|---:|---:|---|
| Sweep arm 5e-6 / 0.999 | `down_lr5e-6_b0.999` | 733.6 | $1.02 | 55 |
| Sweep arm 1.5e-5 / 0.999 | `down_lr1.5e-5_b0.999` | 705.2 | $0.98 | 55 |
| Sweep arm 3e-5 / 0.999 | `down_lr3e-5_b0.999` | 709.6 | $0.98 | 55 |
| Sweep arm 1.5e-5 / 0.95 | `down_lr1.5e-5_b0.95` | 701.8 | $0.97 | 55 |
| Full epoch, steps 101 to 838 | `v3_epoch1` | 4,456.0 | $6.18 | 55 |
| Evaluation of the epoch-1 checkpoint (vLLM) | `generate_v3_epoch1` | 434.2 | $0.60 | 30 |
| **Total** | | **7,740.4 (2.15 GPU-hours)** | **about $10.73** | 55: $10.13, 30: $0.60 |

The sweep cost $3.95 against the $2.50 to $3.00 expected, and the epoch $6.18 against $4.20 (the extra evaluations and saves of section 3). CPU containers: five exports and five code comparisons, about 1,400 s, roughly $0.35 at the list rates as I recall them, unverified. Estimated Modal GPU spend to date is about $22.9, plus an unverified $3 to $4 of CPU and host memory: roughly $173 of the $200 is left.

### 6. Verification

- `pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log`: 416 passed, 2 skipped (both need Halo importable).
- `python scripts/edgethink/gate12_probe.py check-env` on the workstation: 13 pass, 1 fail (`whitehalo_1_3_0`, not installed here), 1 skip, as before.
- No Modal container and no Hugging Face job is running. `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore` and `base_commit` are unchanged; `final_review` is false; nothing was pushed to `public`. `paths.path_c` carries no new evidence: Gate 4 did not pass.

### 7. For the research lead

1. **A second epoch, or a different run.** `checkpoint-838` is resumable, but its schedule has ended at a learning rate of zero; an epoch 2 is a new schedule from these weights, not a continuation. The held-out loss was still falling at step 600 and stopped when the rate did.
2. **How much further the loss has to go.** From 1.006 to 0.196 bought BFCL in full and `dev_math` to a third of the teacher. Nothing measured here says what loss `dev_math` at 44.8% needs.
3. **The math share of the gradient** is about 61% by simulation, below its 76% of the tokens, and math is the suite furthest from its criterion.
4. **Completion length.** A quarter of the `dev_math` completions run into the 8,192-token limit; the efficiency reward of the GRPO stage targets exactly that, but its warm start is supposed to pass Gate 4 first.

## Gate 4 scaled: `mix_75_25_v4`, a second schedule on the locked grid (Run A) and a `g=64` diagnostic (Run B)

- **Timestamp:** 2026-12-03, 02:10Z to 07:50Z.
- **Commits:** `cfff87c3` (v4 tooling, exploratory group size), `a0bb25b0` and `fefa02db` (mix v4, the scaled-run recipe), `61aa6688` (8 rows per micro-batch). This entry is committed with the manifest.
- **Result:** both runs finished their schedules with every loss finite. **Run A (the locked `W3 g=128` grid) took the held-out loss from 0.196 to 0.155 and raised every suite; BFCL is at the teacher's level. Gate 4 is still not passed: 2 of 8 criteria.** Run B, the `g=64` diagnostic, passes 3 of 8. No completion of either checkpoint stutters.
- **Workspace:** every Modal call was preceded by `python -m modal profile current` (`johannabraham72`) and `hf jobs ls` (empty). No Hugging Face job was started. The sealed benchmarks were not read for scoring, uploaded or evaluated; their prompts were read on the workstation for deduplication only, as before. No run hit an out-of-memory error or a non-finite loss, and nothing was retried on a GPU.

### 1. `mix_75_25_v4`

Tracked: `manifests/training_mix_sha256.json`. Data: `artifacts/training_mix/mix_75_25_v4/` (untracked), `edgethink-runs:/datasets/mix_75_25_v4/`, `hf://buckets/johannn05/edgethink-runs/datasets/mix_75_25_v4/` (private).

**Generation** (vLLM 0.32.0 in a Modal Sandbox, one H200, run `generate_onpolicy_v4`): the stock BF16 teacher, the v3 sampling settings (temperature 1.0, top-p 0.95, top-k 64), 8,192 new tokens for math and 4,096 for the rest. 9,000 of 9,000 prompts answered, 17,320,949 tokens at 9,350 tok/s, 195 at the token limit, 0 prompt-token mismatches, 2,129.2 s.

- **Fresh math:** 4,200 problems of `agentica-org/DeepScaleR-Preview-Dataset@b6ae8c60` that are in neither `dev_math` nor `train_math`, taken in the frozen shuffle order and deduplicated against MATH-500, AIME 2024-2026, `dev_math` and `train_math` by the split builder's own procedure (371 candidates removed as overlapping). 189 completions hit the token limit and 237 had no single opened-and-closed thought; 3,774 became rows. The teacher is right on 54.1% of the finished ones; correctness is not a filter.
- **Fresh instruction following and QA:** prompts the v3 mix did not use. I sized the halves by tokens, not by prompts (800 thinking-on and 2,200 thinking-off instruction prompts; 600 and 1,200 QA prompts): a thinking-off turn is less than half as long, and equal prompt counts would not have reached half the tokens. 2,828 and 1,691 rows kept.
- **Tool calling:** the v3 pool twice, the second copy under new ids, as ruled; its prompts are used up. 2,752 rows of the mix are such repeats.

| Category | Rows | On / off (rows) | Supervised tokens | On / off (tokens) | Share |
|---|---:|---:|---:|---:|---:|
| math | 5,395 | 5,395 / 0 | 17,052,724 | all on | 0.7586 |
| instruction following | 3,973 | 1,256 / 2,717 | 2,166,466 | 1,081,860 / 1,084,606 | 0.0964 |
| general QA | 1,604 | 611 / 993 | 1,722,765 | 860,863 / 861,902 | 0.0766 |
| tool calling | 5,452 | 5,452 / 0 | 1,536,690 | all on | 0.0684 |
| **total** | **16,424** | 12,714 / 3,710 | **22,478,645** | | math 0.7586, non-math 0.2414 |

- Thinking-on rows without a thought: **0**. Thinking-off rows: 3,710, each token for token the hub rendering with `enable_thinking=False`. All 12,714 thinking-on rows are identical to the hub rendering up to their first thought.
- 13-gram deduplication of the finished rows against all six evaluation splits: 0 removed, 0 overlaps left. Single-turn tool mask check: 5,452 of 5,452 (3,833 with a call, 1,619 without).
- **Held-out split: the 137 rows the v3 run held out**, reproduced with `datasets` 5.0.1 and Halo's split seed (136 are evaluated; one is over 8,192 tokens). None of them, and no repeat of one, is in the training rows. The mix is also written as a `save_to_disk` directory with explicit `train` and `test` splits, which Halo reads without re-splitting.
- The finalizer now streams rows. The workstation had 1.5 GB of memory free and could not hold the mix twice; two attempts ended in a memory error before the rewrite.

### 2. The check before the scaled run (one H200, run `check_bs8_from838`, 210.9 s)

`checkpoint-838` of the v3 run loaded as `model_name_or_path` (master weights, wrapped afresh, a new optimizer and schedule; no `resume_from_checkpoint`), 8 rows of 8,129 to 8,187 tokens per micro-batch.

| | |
|---|---|
| Held-out loss before the first step, on the v3 held-out rows | **0.1963** (the v3 run's last value: 0.1963) |
| Peak memory, 8 rows of 8,192 tokens | 79.03 GB allocated, 83.49 GB reserved (limit 125 GB) |
| Step time at that length | 14.9 s for 8 rows |
| Student / gradients | 258 wrapped linears; finite and non-zero on all 258 |

The equal loss says two things at once: the weights load as they were trained (no second snapping, nothing lost), and the reproduced held-out split is the v3 run's. **8 rows per micro-batch with 1 accumulation step** was chosen as ruled; by simulation math then gets 69.0% of the gradient of this mix, against 61.0% at 4 rows (its share of the tokens is 75.9%).

### 3. The two runs (one H200 each, concurrently)

| | Run A, mainline | Run B, exploratory |
|---|---|---|
| Grid | W3, group size 128 (locked) | W3, group size 64 (3.25 bits per weight) |
| Student starts from | `checkpoint-838` of the v3 run | the zero-shot checkpoint |
| Mix | `mix_75_25_v4` | `mix_75_25_v3` |
| Learning rate, schedule | 1.5e-5, cosine, 50 warm-up steps | 1.5e-5, cosine, 30 warm-up steps |
| Rows per micro-batch x accumulation | 8 x 1 | 4 x 2 |
| Steps | 2,051 | 838 |
| Optimizer | Halo `AdamWBF16`, beta2 0.999 | the same |
| H200 seconds | 11,758.5 | 4,124.3 |
| Median step, peak reserved | 5.07 s, 85.1 GB | 4.25 s, 73.3 GB |
| Codes changed since its zero-shot checkpoint | 2.92% (0.91% after the v3 epoch) | 1.92% |
| Group scales changed | 84.0% | 73.8% |

**Run A, held-out loss on the v3 held-out rows** (a token mean over batches of 4 rows):

| Step | 0 | 250 | 500 | 750 | 1,000 | 1,250 | 1,500 | 1,750 | 2,000 | 2,051 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Held-out loss | 0.1963 | 0.2249 | 0.2143 | 0.2005 | 0.1852 | 0.1703 | 0.1617 | 0.1563 | 0.1549 | 0.1549 |

Mean training loss per 250 steps: 0.200, 0.202, 0.199, 0.182, 0.168, 0.149, 0.150, 0.143, 0.138. The abort rule (a non-finite loss, or more than 0.26 at step 250) did not fire. **The higher rate first cost ground:** the loss rose from 0.196 to 0.225 by step 250 and was back under its starting value only between steps 750 and 1,000, once the rate had decayed to about half its peak. It was flat over the last 300 steps as the rate reached zero.

**Run B, held-out loss** (the same 136 rows, as Halo's own split of the v3 mix):

| Step | 0 | 200 | 400 | 600 | 800 | 838 |
|---|---:|---:|---:|---:|---:|---:|
| Held-out loss | 0.6184 | 0.2118 | 0.1861 | 0.1636 | 0.1562 | 0.1562 |

The untrained `g=64` student starts at 0.618, against 1.006 for `g=128`.

### 4. Evaluation of both checkpoints

Exports: `edgethink-runs:/checkpoints/qad_w3_g128_v4_epoch1` and `/checkpoints/qad_w3_g64_v3_diag`, 258 of 258 layers exactly on their grid, the base model's configuration, tokenizer and chat template. vLLM on one H200 each: 710 of 710 prompts, 0 prompt-token mismatches (Run A 1,425,849 tokens, 473.6 s; Run B 1,463,467 tokens, 484.4 s). Scored on the workstation, grader `sympy`. One sampling seed per checkpoint.

| Suite | Quantity | BF16 | W3 PTQ (g=128) | g=128 v3 epoch 1 | g=128 v4 scaled (Run A) | g=64 v3 diag (Run B) |
|---|---|---:|---:|---:|---:|---:|
| dev_math (150) | accuracy, % | 52.7 | 0.0 | 18.0 | 28.7 | 26.7 |
| | valid format, % | 82.0 | 0.7 | 60.0 | 66.0 | 68.0 |
| | mean completion tokens | 3,417 | 2,724 | 5,001 | 4,710 | 4,988 |
| | tokens per correct answer | 6,488 | inf | 27,782 | 16,432 | 18,704 |
| | hit the token limit, % | 4.7 | 4.0 | 25.3 | 17.3 | 20.7 |
| | `repetition_8gram_rate`, % | 100.0 | 96.0 | 100.0 | 100.0 | 100.0 |
| | `mean_repeated_ngram_ratio` | 0.187 | 0.051 | 0.178 | 0.181 | 0.183 |
| | `degenerate_loop_rate`, % | 90.7 | 48.0 | 92.7 | 96.7 | 93.3 |
| IFEval (160) | overall, % | 79.4 | 22.5 | 63.7 | 72.5 | 67.5 |
| | thinking on (80), % | 78.8 | 8.8 | 65.0 | 68.8 | 63.7 |
| | thinking off (80), % | 80.0 | 36.2 | 62.5 | 76.2 | 71.2 |
| MMLU-Pro non-math (240) | accuracy, % | 66.2 | 0.4 | 38.3 | 45.4 | 48.8 |
| BFCL (160) | overall, % | 83.1 | 10.0 | 81.2 | 83.8 | 81.9 |
| | call items (120), % | 80.0 | 0.0 | 80.0 | 81.7 | 80.0 |
| | irrelevance items (40), % | 92.5 | 40.0 | 85.0 | 90.0 | 87.5 |
| Thought opened twice in a row | BFCL / IFEval / MMLU-Pro / dev_math | 0 / 0 / 0 / 0 | 23 / 4 / 2 / 3 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

**Gate 4 criteria** (`logs/gate4_runAB_20261203.json`):

| Criterion | Needs | Run A (g=128 v4) | Run B (g=64 v3) |
|---|---:|---|---|
| dev_math accuracy | >= 44.8% | 28.7% FAIL | 26.7% FAIL |
| dev_math valid format | >= 73.8% | 66.0% FAIL | 68.0% FAIL |
| dev_math truncation | <= 9.7% | 17.3% FAIL | 20.7% FAIL |
| dev_math mean repeated 8-gram ratio | <= 0.237 | 0.181 PASS | 0.183 PASS |
| dev_math degenerate-loop rate | <= 95.7% | 96.7% FAIL | 93.3% PASS |
| IFEval | >= 75.4% | 72.5% FAIL | 67.5% FAIL |
| MMLU-Pro non-math | >= 62.9% | 45.4% FAIL | 48.8% FAIL |
| BFCL | >= 79.0% | 83.8% PASS | 81.9% PASS |
| **Passed** | | **2 of 8** | **3 of 8** |

Pre-registered `repetition_8gram_rate`: 100.0% for both against < 40% (BF16: 100.0%), reported unchanged.

What the scores say:

- **Run A moved every suite up on the locked grid.** Against the v3 epoch: dev_math 18.0 to 28.7, IFEval 63.7 to 72.5, MMLU-Pro 38.3 to 45.4, BFCL 81.2 to 83.8. BFCL is above the teacher's 83.1 and IFEval is 2.9 points short of its criterion. With 150 to 240 items and one seed, differences of a few points between two checkpoints are inside sampling noise; the 10-point gains are not.
- **The loss did not buy math at the rate hoped.** The held-out loss fell from 0.196 to 0.155 and dev_math reached 54% of the teacher, from 34%. The target named for this round was a per-token loss of 0.10 to 0.14; the run ended at 0.155.
- **Run A fails the degenerate-loop criterion by two completions** (145 of 150; the limit of 95.7% allows 143). The teacher itself is at 136 of 150, and this criterion was already recorded as close to its ceiling.
- **Run B against the v3 epoch is not a clean comparison of group size.** It beats the `g=128` v3 epoch on every suite (dev_math 26.7 against 18.0, MMLU-Pro 48.8 against 38.3), but at learning rate 1.5e-5 where that epoch ran at 5e-6. What it does show: at 838 steps on the smaller mix `g=64` reaches the held-out loss (0.156) that `g=128` needed a further 2,051 steps on 22.5M tokens to reach (0.155), and from a much better start (0.618 against 1.006 untrained).
- **At equal held-out loss the two are equal on the suites, within noise:** Run A 28.7 / 72.5 / 45.4 / 83.8, Run B 26.7 / 67.5 / 48.8 / 81.9.
- **No stutter:** 0 of 710 completions of either checkpoint open the thought channel twice in a row.

### 5. Volume

After both runs the Volume held about 336 GB, above the 250 GB named in the brief, so the three intermediate checkpoints were deleted: `checkpoint-2000` of Run A, `checkpoint-800` of Run B and `checkpoint-800` of the v3 run. Every final checkpoint is kept and resumable (`checkpoint-2051`, `checkpoint-838` of Run B, `checkpoint-838` of the v3 run, and the v2 pilot's `checkpoint-250`), with the seven exports. About 240 GB now.

### 6. GPU time and cost

H200 at $4.99 per hour. Seconds inside the function or sandbox. Modal's bill is authoritative.

| Job | Run | H200 seconds | Est. cost | Bucket |
|---|---|---:|---:|---|
| Teacher generation for mix v4 | `generate_onpolicy_v4` | 2,129.2 | $2.95 | 55 |
| Batch-of-8 check from `checkpoint-838` | `check_bs8_from838` | 210.9 | $0.29 | 55 |
| Run A | `runA_g128_v4` | 11,758.5 | $16.30 | 55 |
| Run B | `runB_g64_v3` | 4,124.3 | $5.72 | 55 |
| Evaluation of Run A's checkpoint | `generate_runA_g128_v4` | 473.6 | $0.66 | 30 |
| Evaluation of Run B's checkpoint | `generate_runB_g64` | 484.4 | $0.67 | 30 |
| **Total** | | **19,180.9 (5.33 GPU-hours)** | **about $26.59** | 55: $25.26, 30: $1.33 |

**The two runs cost $22.02, against the $14 to $16 expected.** Run A took 3.27 hours, not 1.5 to 2: at 8 rows per micro-batch a step pads to its longest row and takes 5.07 s, and the epoch is 2,051 steps. CPU containers (three exports, two code comparisons): about 880 s, roughly $0.22 at the list rates as I recall them, unverified. Estimated Modal GPU spend to date is about $49.5, plus an unverified $6 to $8 of CPU and host memory: roughly $143 of the $200 is left.

### 7. Verification

- `pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log`: 418 passed, 2 skipped (both need Halo importable).
- `python scripts/edgethink/gate12_probe.py check-env` on the workstation: 13 pass, 1 fail (`whitehalo_1_3_0`, not installed here), 1 skip, as before.
- No Modal container and no Hugging Face job is running. `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore` and `base_commit` are unchanged; `final_review` is false; nothing was pushed to `public`. The locked grid in the manifest is unchanged (W3, group size 128); Run B is recorded under `exploratory_diagnostics`. `paths.path_c` carries no new evidence: Gate 4 did not pass.
- One commit of this round (`a0bb25b0`) went in with a failing test: a shell chain took its exit status from `tail`, not from pytest. The test was fixed in the next commit (`fefa02db`), ten minutes later, before the batch-of-8 check and both runs were launched.

### 8. For the research lead

1. **Gate 4 on the locked grid is 16 points of dev_math away** after 2,889 steps and 31.7M supervised tokens of distillation, with the loss flat at the end of each schedule. IFEval is 2.9 points away and BFCL is passed.
2. **Group size 64 is the cheaper way to the same loss here**, but nothing in hand says it goes further: Run B was not continued, and it ran on the smaller mix. A `g=64` run on mix v4 would answer that; it is a change of the locked grid and needs the approval the brief reserves.
3. **A third schedule at `g=128`** would start from `checkpoint-2051`. Run A showed that 1.5e-5 costs about 750 steps before it gains; a lower peak rate would not pay that toll, at the price of moving fewer codes.
4. **dev_math still fails by length.** 17% of Run A's completions hit the token limit and it spends 16,432 tokens per correct answer against the teacher's 6,488. GRPO is held until Gate 4 passes on all four suites, as ruled.

## Gate 4 on the active `W3 g=64` grid: Run C, two reference baselines on Hugging Face Jobs, and a rollout floor that was not met

- **Timestamp:** 2026-12-03, 08:25Z to 12:35Z.
- **Commits:** `87a47d52` (A(1024), A(2048)), `f981f91e` (the grid amendment, the Run C recipe), `38a61f46` (the Hugging Face Jobs runner, the concise baseline), `b5ad9a6a` (the MMLU-Pro failure diagnostic), `c8aff37d` (the mixed-precision planning helper). This entry is committed with the manifest.
- **Result:** Run C finished its schedule with every loss finite and took the held-out loss from 0.156 to 0.131. **Gate 4 is not passed: 3 of 8 criteria. The rollout floor for Gate 5 is not met either: dev_math is 33.3% against 36.0% and MMLU-Pro non-math is 46.7% against 60.0%.** IFEval (74.4%), BFCL (84.4%) and the stutter count (0 of 710) meet their bars. No rollout was generated and no GRPO run was started. The 20-item MMLU-Pro diagnostic and the mixed-precision planning helper asked for on a miss are both done.
- **Workspace:** `python -m modal profile current` gave `johannabraham72` and `hf jobs ps` was empty before the first launch and again at the end. Both Hugging Face jobs ran in the personal namespace `johannn05` (the runner never passes `--namespace`), and the bucket `johannn05/edgethink-runs` was read back as private before every upload. Sealed MATH-500 and AIME were not read, uploaded or evaluated, and nothing under `reference/` left the workstation. `--resume_from_checkpoint` was not used.

### 1. The grid amendment and the Volume cleanup (no GPU)

- **The active grid is `W3 g=64`** (`docs/COMPETITION_AMENDMENT_EDGETHINK.md`, section 9; `precision_grid` in the manifest): three bits, the seven levels -3 to 3, symmetric, 16-bit activations, the same 258 `model.language_model` decoder linears (3,890,216,960 parameters). Only the group size changed, 128 to 64: 3.250 bits per weight on those layers against 3.125, 60,784,640 packed bytes more. The launchers lock group size 64; a distillation recipe may still name 128, and such a run is labelled as the ablation grid. The three GRPO recipes of Path A and Path B now name 64 too.
- **The `g=128` ladder is kept as the ablation:** `w3_ptq_g128`, the v3 epoch and Run A, with their checkpoints, exports, scores and the recipe `qad_w3_g128.yaml`. `docs/preregistration.md`, `quantization.DEFAULT_GROUP_SIZE` and the Gate 1 and Gate 2 probes stay on 128 and were not run again.
- **A(1024) and A(2048)** are the share of dev_math items answered correctly in a completion of at most 1,024 and 2,048 tokens, from the per-item scores already saved. They decide no gate.
- **Volume cleanup:** three checkpoints nothing reads were deleted before Run C: the v2 pilot's `runs/qad_w3_g128_v2/checkpoint-250` and the exports `checkpoints/qad_w3_g128_step250` and `checkpoints/qad_v3_5.0e-06_b2-0.999_step100`.

### 2. Run C (one H200, run `runC_g64_v4`, 9,802.7 s)

Recipe: `configs/edgethink/recipes/qad_w3_g64.yaml`. Record: `logs/modal_train_eval_runC_g64_v4_qad-train.json`, `artifacts/gate4/qad_g64_v4_runC/`.

- **Start:** the BF16 master weights of Run B's `checkpoint-838`, given as `model_name_or_path` and wrapped afresh (258 layers, 3,890,216,960 trainable parameters). A new `halo.optimizers.adamw_bf16.AdamWBF16` and a new cosine schedule; not a resume. Teacher `google/gemma-4-E4B-it@4ecc2ba6`, frozen, BF16. Trainer `DistributedTeacherDistillationTrainer`.
- **Settings:** `mix_75_25_v4`, one epoch (2,051 steps), learning rate 8e-6 with 50 warm-up steps (7.84e-6 at step 50, 8e-6 at 51, 0 at the end), beta2 0.999, 4 rows per micro-batch and 2 accumulation steps, 8,192 tokens, held-out loss every 250 steps on the 137 held-out rows.
- **Guards:** the held-out loss before the first step was **0.1562**, Run B's last value (0.156), so the weights loaded as intended. At step 250 it was 0.1668, under the abort line of 0.19. No loss was non-finite and the run was not aborted.

| Step | 0 | 250 | 500 | 750 | 1,000 | 1,250 | 1,500 | 1,750 | 2,000 | 2,051 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Held-out loss | 0.1562 | 0.1668 | 0.1615 | 0.1551 | 0.1471 | 0.1391 | 0.1342 | 0.1315 | 0.1308 | 0.1307 |

| Steps | 1-250 | 251-500 | 501-750 | 751-1,000 | 1,001-1,250 | 1,251-1,500 | 1,501-1,750 | 1,751-2,000 | 2,001-2,051 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean train loss | 0.1514 | 0.1561 | 0.1571 | 0.1455 | 0.1408 | 0.1233 | 0.1272 | 0.1243 | 0.1175 |

- The held-out loss rose for the first 250 steps and was back under its starting value by step 750, as in Run A, with a third of the rise (0.011 above the start at step 250, against 0.029). The last 300 steps moved it by 0.0008: the schedule had cooled.
- **Peak memory:** 73.6 GB reserved, 70.6 GB allocated, on a 150 GB device. **Median step:** 4.17 s (Run A at 8 rows per micro-batch: 5.07 s). Training took 9,692.7 s of the job's 9,802.7 s.
- **Codes changed:** 2.93% of the 3,890,216,960 codes differ from the zero-shot `w3_ptq_g64` checkpoint's (113,798,428; 2,675 of them by more than one level), and 83.7% of the group scales. The export has 258 of 258 layers on the grid.
- **Checkpoints:** `runs/qad_w3_g64_v4_from838/checkpoint-2051` (resumable) and `checkpoint-2000` beside it; export `checkpoints/qad_w3_g64_v4_epoch1`.

### 3. The two reference baselines on Hugging Face Jobs

`scripts/edgethink/hf_jobs_vllm.py` runs one GPU job in Halo's vLLM image (`vllm-0.32.0-1.3.0`). The private bucket is its only mount; the job unpacks the committed checkout (`git archive HEAD`) from it and runs the client the Modal Sandbox runs, so both answer a requests file the same way. It refuses anything under `reference/`, caps a job at two hours, cancels a job that did not end by itself and lists what is still active. Both jobs ran on `rtx-pro-6000` at $2.75/h, not on `h200` at $5.00/h: the image runs there and the server is ready in 180 to 190 s.

**Baseline A, the concise prompt** (job `6b1130f4219d723235d64234`, 342 s, $0.26). The BF16 teacher on dev_math with one sentence added to the closing line: "Be concise and avoid unnecessary repetition." Same items, seeds and sampling settings as the plain-prompt run. 150 of 150 answered, 466,069 tokens.

| dev_math (150), BF16 teacher | Plain prompt | Concise prompt |
|---|---:|---:|
| Accuracy | 52.7% | 56.0% (Wilson 95%: 48.0 to 63.7) |
| A(1024) | 5.3% | 13.3% |
| A(2048) | 20.0% | 30.7% |
| Valid format | 82.0% | 88.7% |
| Mean tokens | 3,417 | 3,107 |
| Tokens per correct answer | 6,488 | 5,548 |
| Hit the token limit | 4.7% | 8.7% |

The paired difference in accuracy is +3.3 points with a 95% bootstrap interval of -4.0 to +10.7 (19 items correct only with the concise prompt, 14 only with the plain one): not distinguishable from zero. The gain is in short answers: one sentence in the prompt adds 8 points to A(1024) and 10.7 to A(2048) and trains nothing. This column is the baseline for any claim that a trained checkpoint thinks more briefly.

**Baseline B, Google's own 4-bit checkpoint** (job `6b1132d6219d723235d646fa`, 485 s, $0.37). `google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa2357fb2bad8c51699a7558a4d1a965bb`: compressed-tensors, pack-quantized, 4 bits, group size 32, symmetric, so 4.5 bits per weight on the linears of the text decoder; the towers, both embedding projections and `lm_head` are not quantized. vLLM 0.32.0 serves it with its Marlin kernel. Its `tokenizer.json` differs from the base model's file but has the same vocabulary and gives the same ids on all 710 prompts. 710 of 710 answered, 1,182,558 tokens, 0 prompt-token mismatches. It is a reference, not a candidate.

- It keeps IFEval (83.8%), MMLU-Pro (64.2%) and BFCL (83.8%) at the teacher's level and passes those three Gate 4 criteria.
- **It loses a third of dev_math: 35.3% against 52.7%.** 70 of its 150 completions have no valid format: 50 end by themselves with an answer that is not in `\boxed{}`, and 20 run into the token limit. The scorer was not changed for it. It passes 5 of the 8 criteria.
- `google/gemma-4-E4B-it-qat-q4_0-unquantized@476025a0` holds BF16 weights from before quantization, so it is not a 4-bit model; it was not run.

### 4. Evaluation of Run C

The 710 retention prompts with the hub template, as for every checkpoint before: one H200 each for `w3_ptq_g64` (482.6 s) and Run C (438.6 s), 710 of 710 answered, 0 prompt-token mismatches. Scored locally: `artifacts/gate3_baselines/w3_ptq_g64/`, `artifacts/gate4/qad_g64_v4_runC/`, `logs/gate4_runC_20261203.json`. One seed per checkpoint.

| | BF16 | Concise BF16 | Google W4 QAT | W3 PTQ g=128 | W3 PTQ g=64 | W3 g=128 v3 | W3 g=128 v4 | W3 g=64 v3 | W3 g=64 v4 (Run C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev_math accuracy | 52.7% | 56.0% | 35.3% | 0.0% | 1.3% | 18.0% | 28.7% | 26.7% | 33.3% |
| dev_math A(1024) | 5.3% | 13.3% | 5.3% | 0.0% | 0.7% | 2.7% | 4.7% | 4.7% | 6.7% |
| dev_math A(2048) | 20.0% | 30.7% | 14.0% | 0.0% | 0.7% | 8.7% | 9.3% | 11.3% | 13.3% |
| dev_math valid format | 82.0% | 88.7% | 53.3% | 0.7% | 14.7% | 60.0% | 66.0% | 68.0% | 71.3% |
| dev_math mean tokens | 3,417 | 3,107 | 3,905 | 2,724 | 4,140 | 5,001 | 4,710 | 4,988 | 4,413 |
| dev_math tokens per correct | 6,488 | 5,548 | 11,052 | inf | 310,506 | 27,782 | 16,432 | 18,704 | 13,239 |
| dev_math truncated | 4.7% | 8.7% | 13.3% | 4.0% | 8.0% | 25.3% | 17.3% | 20.7% | 15.3% |
| IFEval overall | 79.4% |  | 83.8% | 22.5% | 40.0% | 63.7% | 72.5% | 67.5% | 74.4% |
| IFEval thinking on | 78.8% |  | 81.2% | 8.8% | 35.0% | 65.0% | 68.8% | 63.7% | 73.8% |
| IFEval thinking off | 80.0% |  | 86.2% | 36.2% | 45.0% | 62.5% | 76.2% | 71.2% | 75.0% |
| MMLU-Pro non-math | 66.2% |  | 64.2% | 0.4% | 12.1% | 38.3% | 45.4% | 48.8% | 46.7% |
| BFCL overall | 83.1% |  | 83.8% | 10.0% | 34.4% | 81.2% | 83.8% | 81.9% | 84.4% |
| BFCL call | 80.0% |  | 82.5% | 0.0% | 23.3% | 80.0% | 81.7% | 80.0% | 81.7% |
| BFCL irrelevance | 92.5% |  | 87.5% | 40.0% | 67.5% | 85.0% | 90.0% | 87.5% | 92.5% |
| Thought opened twice in a row | 0 | 0 | 0 | 32 | 28 | 0 | 0 | 0 | 0 |

The concise column is dev_math only. Stutters are counted over all 710 completions, for the concise column over its 150. By suite (BFCL / IFEval / MMLU-Pro / dev_math) the `W3 PTQ g=64` stutters are 3 / 3 / 21 / 1 and the `g=128` ones 23 / 4 / 2 / 3.

**Gate 4 criteria** (`logs/gate4_runC_20261203.json`), unchanged:

| Criterion | Needs | Run C (g=64 v4) | Run B (g=64 v3) | W3 PTQ g=64 | Google W4 QAT (reference) |
|---|---:|---|---|---|---|
| dev_math accuracy | >= 44.8% | 33.3% FAIL | 26.7% FAIL | 1.3% FAIL | 35.3% FAIL |
| dev_math valid format | >= 73.8% | 71.3% FAIL | 68.0% FAIL | 14.7% FAIL | 53.3% FAIL |
| dev_math truncation | <= 9.7% | 15.3% FAIL | 20.7% FAIL | 8.0% PASS | 13.3% FAIL |
| dev_math mean repeated 8-gram ratio | <= 0.237 | 0.182 PASS | 0.183 PASS | 0.103 PASS | 0.183 PASS |
| dev_math degenerate-loop rate | <= 95.7% | 94.0% PASS | 93.3% PASS | 90.0% PASS | 91.3% PASS |
| IFEval | >= 75.4% | 74.4% FAIL | 67.5% FAIL | 40.0% FAIL | 83.8% PASS |
| MMLU-Pro non-math | >= 62.9% | 46.7% FAIL | 48.8% FAIL | 12.1% FAIL | 64.2% PASS |
| BFCL | >= 79.0% | 84.4% PASS | 81.9% PASS | 34.4% FAIL | 83.8% PASS |
| **Passed** | | **3 of 8** | **3 of 8** | **3 of 8** | **5 of 8** |

**The rollout floor for Gate 5** (ruled on 3 December; it is not Gate 4):

| Bar | Needs | Run C | |
|---|---:|---:|---|
| dev_math | >= 36.0% | 33.3% (50 of 150) | **missed** by 4 items |
| IFEval | >= 74.0% | 74.4% (119 of 160) | met, with no item to spare |
| MMLU-Pro non-math | >= 60.0% | 46.7% (112 of 240) | **missed** by 32 items |
| BFCL | >= 79.0% | 84.4% (135 of 160) | met |
| Thought opened twice in a row | 0 of 710 | 0 | met |

Two bars missed, so the 16,000-rollout job was not run.

What the scores say:

- **Run C is the best 3-bit checkpoint so far on dev_math, IFEval and BFCL.** Against Run B, its starting point: dev_math 26.7 to 33.3, IFEval 67.5 to 74.4, BFCL 81.9 to 84.4, truncation 20.7% to 15.3%, tokens per correct answer 18,704 to 13,239. BFCL is above the teacher's 83.1.
- **MMLU-Pro did not move.** 45.4% (Run A), 48.8% (Run B) and 46.7% (Run C) are three checkpoints with held-out losses of 0.155, 0.156 and 0.131, and with 240 items their differences are inside sampling noise. The loss fell by a sixth between Run B and Run C and this suite stayed where it was.
- **The loss target was reached and the math was not.** The round before named a per-token loss of 0.10 to 0.14 as the aim; Run C ended at 0.131 and dev_math is at 63% of the teacher.
- **On dev_math Run C at 3.25 bits per weight is level with Google's checkpoint at 4.5** (33.3% and 35.3%, two points apart on 150 items), and its answers are better formed (71.3% valid against 53.3%). On MMLU-Pro it is 17.5 points behind that checkpoint. One checkpoint each and two different training recipes, so this is an observation, not a comparison of bit widths.
- **Short answers:** A(2048) is 13.3% for Run C against 20.0% for the teacher and 30.7% for the teacher with the concise prompt. Run C still writes 4,413 tokens for a dev_math item against the teacher's 3,417.
- **No stutter:** 0 of 710 completions open the thought channel twice in a row. The zero-shot `g=64` checkpoint does it 28 times.

### 5. The MMLU-Pro failures: 128 items sorted, 20 read by hand

`scripts/edgethink/mmlu_failure_diagnostic.py` (CPU), report `artifacts/gate4/qad_g64_v4_runC/mmlu_failures.json`. It labels each failed item in this order: **truncated** (hit the token limit), **format** (no valid answer letter), **rambling reasoning** (more tokens than 90% of the teacher's completions on the suite, 3,158, or a larger share of repeated 8-grams than 90% of them, 0.235), otherwise **concise miss**. A first version used the degenerate-loop detector for "rambling"; it fires on ordinary completions (the teacher's own rate on dev_math is above 90%), so the thresholds are taken from the teacher.

| | Failed | Truncated | Format | Rambling reasoning | Concise miss | Teacher also wrong |
|---|---:|---:|---:|---:|---:|---:|
| All failed items of Run C | 128 | 7 | 0 | 35 | 86 | 68 |
| of these, the teacher was right | 60 | 4 | 0 | 20 | 36 | |
| **Seeded sample of 20** (seed 20261203) | 20 | 4 | 0 | 3 | 13 | 12 |
| of these, the teacher was right | 8 | 2 | 0 | 1 | 5 | |

Item by item against the teacher: both right 99, teacher only 60, Run C only 13, neither 68.

I read the 20 sampled completions; the labels hold.

- **The 4 truncated ones** are calculation loops; one never closes its thought.
- **The 3 rambling ones** derive a number that matches no option and then pick one "by numerical coincidence" or "assuming a typo".
- **The 13 concise misses** are fluent, well formatted and confident, with the wrong letter. The teacher misses 12 of the 20 too.

| Subject | Items | Teacher right | Run C right | Difference, points |
|---|---:|---:|---:|---:|
| engineering | 19 | 14 | 6 | -42 |
| chemistry | 19 | 13 | 7 | -32 |
| physics | 18 | 13 | 8 | -28 |
| philosophy | 18 | 12 | 8 | -22 |
| business | 19 | 15 | 11 | -21 |
| biology | 19 | 14 | 10 | -21 |
| computer science | 19 | 15 | 11 | -21 |
| economics | 19 | 14 | 11 | -16 |
| psychology | 18 | 11 | 9 | -11 |
| law | 18 | 9 | 7 | -11 |
| history | 18 | 9 | 7 | -11 |
| health | 18 | 12 | 10 | -11 |
| other | 18 | 8 | 7 | -6 |
| **all** | **240** | **159** | **112** | **-20** |

**It is not a format or a length problem.** No failure is a format failure and 7 of 128 are truncations; fixing both would add at most 7 items where 32 are missing. Two thirds of the failures are short, confident wrong answers, and the loss is largest in the subjects that need a calculation carried through (engineering, chemistry, physics). With 18 or 19 items a subject, single rows are noisy; the ordering is the finding. The diagnostic cannot say whether the facts are gone from the weights or the reasoning over them is less exact.

### 6. A planning helper for mixed precision by module kind (nothing trained)

`quantization/mixed_precision.py` with `tests/edgethink/test_mixed_precision.py`. `plan_mixed_precision` sizes an assignment of bit widths to module kinds (`q_proj`, `down_proj`, or the groups `attention` and `mlp`) from the module manifest; `apply_bits_by_kind` sets those widths on a model that is already wrapped. **The active grid is unchanged:** no recipe, launcher or export reads the module, and a test holds that. No GPU job ran for it.

| Assignment at `g=64` | Bits per weight, decoder linears | Packed size | Added |
|---|---:|---:|---:|
| W3 everywhere (active) | 3.250 | 1,580.4 MB | |
| W4 on `o_proj` | 3.316 | 1,612.5 MB | +32.1 MB |
| W4 on attention (`q`, `k`, `v`, `o`) | 3.401 | 1,653.8 MB | +73.4 MB |
| W4 on `o_proj` and `down_proj` | 3.599 | 1,750.1 MB | +169.7 MB |
| W4 on attention and `down_proj` | 3.684 | 1,791.4 MB | +211.0 MB |
| W4 on the MLP (`gate`, `up`, `down`) | 4.099 | 1,993.3 MB | +412.9 MB |
| W4 everywhere | 4.250 | 2,066.7 MB | +486.3 MB |

The three MLP kinds hold 28.3% of the decoder-linear parameters each (42 layers, 1,101.0M); `q_proj` and `o_proj` 6.6% each (42 layers, 256.9M); `k_proj` and `v_proj` 0.9% each (24 layers, 36.7M). Attention is cheap to raise and the MLP is not. **These are sizes only.** Which kind deserves the extra bit is not measured: no per-kind quantization error or sensitivity was computed.

### 7. Volume

`edgethink-runs` holds **251.6 GiB** (walked file by file on 3 December, after Run C):

| Path | GiB |
|---|---:|
| `runs/qad_w3_g64_v4_from838` (Run C: `checkpoint-2000` and `checkpoint-2051`) | 58.66 |
| `runs/qad_w3_g128_v4_from838` (Run A) | 29.33 |
| `runs/qad_w3_g128_v3_5.0e-06_b2-0.999` (v3 epoch) | 29.33 |
| `runs/qad_w3_g64_v3_diag` (Run B) | 29.33 |
| Six exports under `checkpoints/`, 14.83 each | 88.98 |
| `hf/` (model cache, datasets) | 15.23 |
| Datasets, generations and reports | 0.74 |

Run C's `checkpoint-2000` (29.33 GiB) is the one checkpoint nothing needs: `save_total_limit: 2` kept it beside the final one. I left it in place; deleting it is a one-line `modal volume rm`. The Hugging Face bucket `johannn05/edgethink-runs` is private and holds 521 MB in 62 files (code archives, the training mixes, request files, completions and the Gate 2 reports; no checkpoint).

### 8. GPU time and cost

| Job | Platform | Run | GPU seconds | Est. cost | Bucket |
|---|---|---|---:|---:|---|
| Run C | Modal, H200 | `runC_g64_v4` | 9,802.7 | $13.59 | 55 |
| Evaluation of `w3_ptq_g64` | Modal, H200 | `generate_w3_ptq_g64` | 482.6 | $0.67 | 30 |
| Evaluation of Run C's checkpoint | Modal, H200 | `generate_runC_g64_v4` | 438.6 | $0.61 | 30 |
| **Modal** | | | **10,723.9 (2.98 GPU-hours)** | **about $14.86** | 55: $13.59, 30: $1.28 |
| Baseline A, concise prompt | HF Jobs, RTX PRO 6000 | `concise_bf16` | 342 | $0.26 | 30 |
| Baseline B, Google W4 QAT | HF Jobs, RTX PRO 6000 | `google_w4a16_ct` | 485 | $0.37 | 30 |
| **Hugging Face Jobs** | | | **827 (0.23 GPU-hours)** | **about $0.63** | 30: $0.63 |
| **Total** | | | **11,550.9 (3.21 GPU-hours)** | **about $15.50** | 55: $13.59, 30: $1.91 |

- **Modal's billing report puts this round at $15.45** (08:00Z to 12:00Z on 3 December, CPU and memory included, the two CPU jobs with it): $14.13 for `edgethink-train-eval` and $1.32 for the two evaluation sandboxes.
- **Modal to date: $67.02 billed, about $132.98 of the $200 of credit left.** Earlier entries estimated CPU and host memory at $6 to $8 on top of the GPU price; the bill puts them near $2.70.
- **Hugging Face Jobs to date: about $2.40** ($1.77 for Gate 2, $0.63 here). By that arithmetic about $149.37 of the 150 credits is left. I could not read the balance from the account, so check it on the billing page.
- **`rtx-pro-6000` against `h200` for generation:** 4,168 tok/s on the 710 prompts at $2.75/h, against 6,348 to 7,103 tok/s on a Modal H200 at $4.99/h: about 5.5 against 4.6 to 5.1 million tokens per dollar. The checkpoints and kernels differ (a packed W4 checkpoint against BF16-format ones), so this is indicative only.

### 9. Deviations and loose ends

- **The `w3_ptq_g64` evaluation ran while Run C trained**, not next to Run C's own evaluation: its checkpoint existed already and a second H200 was free. Same prompts, template and client.
- **The mixed-precision helper was drafted before Run C's scores were in** and committed only after the miss. It is CPU-only either way.
- **The `w3_ptq_g64` export's sidecar still says `exploratory_grid: true`.** It was exported while `g=128` was the locked grid, and it was not exported again. Its codes are the active grid's.
- **Three Volume checkpoints were deleted** (section 1). None was an evaluated checkpoint of the ablation ladder.
- **Hardware for the baselines:** `rtx-pro-6000`, the cheaper flavour, not `h200`.
- **A long sentence** in the message of `38a61f46` is over the voice scanner's limit; the commit was not rewritten.

### 10. Verification

- `python -m pytest tests/edgethink/ -v > logs/latest.log 2>&1`: 442 passed, 2 skipped (both need Halo importable).
- `python scripts/edgethink/gate12_probe.py check-env` on the workstation: 13 pass, 1 fail (`whitehalo_1_3_0`, not installed here), 1 skip, as before.
- No Modal container and no Hugging Face job is running (`modal container list` empty, `hf jobs ps` empty). The app `edgethink-sandboxes` stays deployed with no task; it costs nothing idle.
- `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore` and `base_commit` are unchanged; `final_review` is false; `paths.path_c` in the manifest is untouched, because Gate 4 did not pass; nothing was pushed to `public`.

### 11. For the research lead

1. **Run C missed the rollout floor on dev_math (33.3% against 36.0%) and on MMLU-Pro (46.7% against 60.0%).** No rollouts, no GRPO. The dev_math miss is 4 items and inside sampling noise of the bar; the MMLU-Pro miss is 32 items and is not.
2. **More distillation of this kind is unlikely to close MMLU-Pro.** Three checkpoints between loss 0.156 and 0.131 sit at 45% to 49%, and the failures are confident wrong answers, not format or length. General QA is 7.7% of the mix's tokens, and Google's 4.5-bit checkpoint keeps the suite at 64.2%: both a thinner knowledge signal and the third bit are candidates, and nothing in hand separates them.
3. **The cheapest test of the bit-width explanation needs no training:** snap Run C's BF16 master weights with W4 on one kind at a time (`o_proj`, attention, `down_proj`) and run the 240 MMLU-Pro prompts on each, about $0.65 an evaluation. It needs an export that reads per-kind bits, which is not built, and any mixed grid is a change of the locked grid that needs approval.
4. **The token-efficiency claim has a new baseline to beat:** the teacher with one sentence of prompt reaches A(2048) 30.7% and 5,548 tokens per correct answer. Run C is at 13.3% and 13,239.
5. **Open decisions, all yours:** whether the MMLU-Pro floor of 60.0% stands for a 3.25-bit model, whether to test mixed precision, and whether to rebalance the mix toward QA. I changed none of them.

## Zero-training sweep on Run C's master weights: master against grid, and a fourth bit by module kind

- **Timestamp:** 2026-12-03, about 15:00Z to 19:09Z.
- **Commits:** `8ed680f7` (the per-kind snapper, the sweep runner, the report, both CPU diagnostics), `c98a7339` (two safeguards before the paid run). This entry is committed with the manifest and the Volume-to-bucket copy script.
- **Result:** All seven variants ran and passed as jobs. **Run C's loss is split between its master weights and the 3-bit grid:** served unsnapped, the master weights score 57.1% on MMLU-Pro and 38.0% on dev_math, against 66.2% and 52.7% for the teacher and 46.7% and 33.3% on the active grid. `W4` everywhere on Run C's weights returns to the unsnapped level (56.7%, 38.7%), and no cheaper assignment is separable from `W3`. **The stock model snapped to `W4 g=64` with no training scores 63.3% and 43.3%, above every Run C variant.** Google's `W4` QAT checkpoint loses most of its dev_math score to the missing `\boxed{}`: 34 of its 50 unboxed answers are right. No grid was changed and no training was run.
- **What this is and is not:** a diagnostic without training. The active grid stays `W3 g=64` on all 258 decoder linears; `precision_grid`, the launchers' lock and `paths.path_c` are unchanged. No variant is a candidate checkpoint: each was written to a job's disk, served once and deleted. One seed per variant, 240 and 150 prompts, so a difference of 6 points on MMLU-Pro or 8 on dev_math is inside sampling noise.
- **Workspace:** `python -m modal profile current` gave `johannabraham72`; `hf auth whoami` gave `johannn05`. Both Hugging Face jobs ran in the personal namespace (the runner never passes `--namespace`), and the bucket `johannn05/edgethink-runs` was read back as private before every upload, by the workstation and again inside the Modal container. Sealed MATH-500 and AIME were not read, uploaded or evaluated: the 390 prompts are the frozen MMLU-Pro non-math (240) and dev_math (150) rows of the retention requests. Nothing under `reference/` left the workstation.

### 1. Volume cleanup and the per-kind snapper (no GPU)

- **Deleted from the Volume:** `runs/qad_w3_g64_v4_from838/checkpoint-2000` (29.33 GiB). `checkpoint-2051`, the export `checkpoints/qad_w3_g64_v4_epoch1` and every other final checkpoint are kept. By arithmetic the Volume holds about 222.3 GiB (251.6 before).
- **`snap_checkpoint_by_kind`** (`quantization/mixed_precision.py`, command line `scripts/edgethink/snap_by_kind.py`) reads a directory of BF16 master weights and writes a BF16 checkpoint in which each of the 258 decoder linears is snapped at group size 64 to the bit width of its kind: 4 for a kind or group named in `--bits`, 3 for the rest. It calls `quantization.ste.snap_weight`, the function the wrapped model snaps with (a test compares the two on the same weight). Every snapped tensor is checked against its grid (largest code, at most 7 or 15 values per group), every other tensor is written as read, and each written file is read back and compared byte for byte. It needs torch and safetensors only, so it runs in the vLLM image.
- **The locked export does not pass through it.** `export_w3_ptq.py` is unchanged, and a test refuses any script outside the three diagnostic ones that names the helper.

### 2. Staging Run C's master weights in the private bucket

- **What was staged:** `runs/qad_w3_g64_v4_from838/checkpoint-2051/model.safetensors` (15,882,477,500 bytes, 2,076 BF16 tensors, SHA-256 `fb308bb9...ca7e5756`) and the base model's seven non-weight files from the export directory, as `hf://buckets/johannn05/edgethink-runs/checkpoints/runC_master_bf16/`. The file holds all 258 decoder linears, unsnapped (60 to 64 distinct values per group of 64 where a snapped one has at most 7). The stock file has 54 more tensors: `k_proj`, `v_proj` and `k_norm` of layers 24 to 41, which the model class does not use and the trainer does not save.
- **First route, abandoned:** `modal volume get` to the workstation (25 minutes), then `hf buckets sync` from there. The upload ran at about 3 MB/s, failed once on a network error after 84 minutes and was stopped about 50 minutes into its retry.
- **Second route, used:** `scripts/edgethink/modal_stage_bucket.py`, a Modal CPU container that mounts the Volume and copies straight into the bucket: 97.2 s in all, 79.4 s for the weights. It needs the Hugging Face token on Modal: the secret `edgethink-hf-token` was created from the workstation's login on your instruction. The value was never printed, logged or committed. **The secret is still there; delete it with `modal secret delete edgethink-hf-token` when no further copy is planned.**
- **The workstation's download was corrupt.** Its SHA-256 differs from the Volume file's at the same size. Hashed in 64 MiB blocks, 4 of 237 blocks differ (163, 188, 206, 232); the Volume file gave the same digest on two separate reads. The first route would have uploaded damaged weights, and nothing in it would have said so. The local copy is deleted; the bucket copy comes from the Volume. `modal volume get` of a multi-gigabyte file should be followed by a digest check.
- **Review before spending:** an independent reviewer read the in-job path and found no blocking defect. Two of its suggestions went in as `c98a7339`: the vLLM client raises if a server already answers on the port (a leftover server would answer for the next variant), and the snapper checks that all targets exist before it loads anything.

### 3. The sweep: two `rtx-pro-6000` jobs, seven variants (Hugging Face Jobs)

Runner: `scripts/edgethink/hf_jobs_snap_sweep.py`; variants: `configs/edgethink/snap_sweep.json`; records: `logs/hf_sweep_sweep1.json`, `logs/hf_sweep_sweep2.json`; completions: `artifacts/gate4_mixed_sweep/<variant>/` and `hf://buckets/johannn05/edgethink-runs/gate4_mixed_sweep/`.

- **Each job** ran Halo's image `vllm-0.32.0-1.3.0` with the bucket as its only mount. Per variant it copied the master weights to its own disk once (30 s), snapped them on the GPU to `/tmp/snapped_variant` (12 to 24 s), served that directory with vLLM, answered the 390 prompts, copied the completions to the bucket and deleted the checkpoint. The unsnapped variant was served from the copy of the master weights; the stock model was fetched from the Hub at `4ecc2ba6` inside the job.
- **Prompts and sampling:** the 240 MMLU-Pro non-math and 150 dev_math rows of `artifacts/generation/retention/requests.jsonl`, copied unchanged: the Hub chat template, temperature 1.0, top_p 0.95, top_k 64, at most 8,192 new tokens. Each row carries its own seed, as in every earlier run of these prompts; the plan said "seed 0", which is the settings' base seed.
- **Scoring:** `scripts/edgethink/snap_sweep_report.py` with the frozen scorers (`score_mmlu_pro`, `score_dev_math`, SymPy grader), and the same two suites read out of the three four-suite reference runs.

| Job | Variant | Snap report | Variant time | Server ready | Tokens | tok/s | Truncated (of 390) |
|---|---|---|---:|---:|---:|---:|---:|
| `sweep1` `6b11b34f9a452457e186099e` | `runC_master_bf16` | not snapped | 463.5 s | 165 s | 1,101,691 | 4,207 | 25 |
| | `runC_w4_attn` | 132 layers at `W4`, 126 at `W3` | 478.3 s | 165 s | 1,198,668 | 4,209 | 35 |
| | `runC_w4_o_down` | 84 at `W4`, 174 at `W3` | 398.1 s | 105 s | 1,236,464 | 4,465 | 33 |
| `sweep2` `6b11b4559a452457e1860af2` | `runC_w4_attn_down` | 174 at `W4`, 84 at `W3` | 536.5 s | 170 s | 1,260,079 | 4,167 | 36 |
| | `runC_w4_mlp` | 126 at `W4`, 132 at `W3` | 389.6 s | 105 s | 1,186,216 | 4,420 | 37 |
| | `runC_w4_all` | 258 at `W4` | 383.8 s | 105 s | 1,163,626 | 4,429 | 32 |
| | `stock_w4_ptq_g64` | 258 at `W4` (2,130 tensors) | 348.7 s | 100 s | 936,873 | 4,302 | 8 |

- **Every variant passed as a job:** 390 of 390 answered, no failed request, no prompt-token mismatch, both sanity prompts answered. In every snapped variant all 258 layers were changed by the snap and found on their grid, and the other 1,818 tensors (1,872 for the stock file) were written as read.
- **Each variant's answers are its own:** no two variants share a single identical completion among the 390, so no server answered for another variant's weights.

### 4. Results: master weights against the grid, and where a fourth bit helps

| Checkpoint | `W4` on | bpw | MB over `W3 g=64` | MMLU-Pro | eng. | chem. | phys. | dev_math | A(1024) | A(2048) | Valid format | Mean tokens | Tokens per correct | Truncated | Stutters |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 teacher | - | 16.000 | +6,200.0 | 66.2% | 14/19 | 13/19 | 13/18 | 52.7% | 5.3% | 20.0% | 82.0% | 3,417 | 6,488 | 4.7% | 0 |
| Google `W4` QAT (group 32) | all, its own QAT | 4.500 | +607.8 | 64.2% | 13/19 | 13/19 | 13/18 | 35.3% | 5.3% | 14.0% | 53.3% | 3,905 | 11,052 | 13.3% | 0 |
| Run C `W3 g=64` (active grid) | none | 3.250 | +0.0 | 46.7% | 6/19 | 7/19 | 8/18 | 33.3% | 6.7% | 13.3% | 71.3% | 4,413 | 13,239 | 15.3% | 0 |
| `runC_w4_attn` | q/k/v/o | 3.401 | +73.4 | 45.4% | 9/19 | 7/19 | 7/18 | 32.7% | 5.3% | 11.3% | 70.0% | 4,616 | 14,132 | 21.3% | 0 |
| `runC_w4_o_down` | o, down | 3.599 | +169.7 | 52.1% | 9/19 | 7/19 | 11/18 | 34.7% | 5.3% | 14.0% | 71.3% | 4,591 | 13,244 | 19.3% | 0 |
| `runC_w4_attn_down` | q/k/v/o, down | 3.684 | +211.0 | 52.1% | 10/19 | 10/19 | 11/18 | 36.7% | 6.0% | 13.3% | 72.7% | 4,608 | 12,568 | 18.7% | 0 |
| `runC_w4_mlp` | gate/up/down | 4.099 | +412.9 | 48.8% | 10/19 | 7/19 | 10/18 | 29.3% | 4.7% | 12.0% | 57.3% | 4,578 | 15,608 | 22.0% | 0 |
| `runC_w4_all` | all | 4.250 | +486.3 | 56.7% | 9/19 | 11/19 | 11/18 | 38.7% | 6.0% | 13.3% | 72.7% | 4,477 | 11,579 | 18.0% | 0 |
| `stock_w4_ptq_g64` | all (stock weights) | 4.250 | +486.3 | 63.3% | 8/19 | 13/19 | 15/18 | 43.3% | 4.0% | 14.7% | 67.3% | 3,526 | 8,137 | 4.7% | 0 |
| `runC_master_bf16` | - (unsnapped) | 16.000 | +6,200.0 | 57.1% | 11/19 | 12/19 | 12/18 | 38.0% | 6.0% | 13.3% | 65.3% | 4,156 | 10,937 | 15.3% | 0 |

Tokens, tokens per correct answer, valid format and truncation are dev_math's. "Stutters" counts completions of both suites that open the thought channel twice in a row. The Google checkpoint's size assumes its packed layers are the same 258 linears; it was not measured. For scale, the zero-shot `w3_ptq_g64` checkpoint scored 12.1% and 1.3% on these two suites.

Paired differences on the same items, with a 95% bootstrap interval over items (10,000 resamples, one seed per checkpoint):

| Arm minus baseline | MMLU-Pro non-math (240) | dev_math (150) |
|---|---|---|
| Run C master, unsnapped, minus BF16 teacher | **-9.2** [-14.2, -4.2] | **-14.7** [-23.3, -6.0] |
| Run C `W3 g=64` minus Run C master | **-10.4** [-17.5, -3.3] | -4.7 [-12.7, +3.3] |
| `runC_w4_all` minus Run C master | -0.4 [-6.2, +5.4] | +0.7 [-7.3, +9.3] |
| `runC_w4_attn` minus Run C `W3` | -1.2 [-7.9, +5.4] | -0.7 [-8.7, +7.3] |
| `runC_w4_o_down` minus Run C `W3` | +5.4 [-0.8, +11.2] | +1.3 [-6.7, +8.7] |
| `runC_w4_attn_down` minus Run C `W3` | +5.4 [-1.2, +12.1] | +3.3 [-6.0, +12.0] |
| `runC_w4_mlp` minus Run C `W3` | +2.1 [-5.0, +9.2] | -4.0 [-12.7, +4.7] |
| `runC_w4_all` minus Run C `W3` | **+10.0** [+3.8, +16.7] | +5.3 [-3.3, +13.3] |
| `stock_w4_ptq_g64` minus Run C `W3` | **+16.7** [+10.0, +23.3] | **+10.0** [+0.7, +19.3] |
| `stock_w4_ptq_g64` minus Run C master | **+6.2** [+0.4, +12.5] | +5.3 [-3.3, +14.0] |
| `stock_w4_ptq_g64` minus BF16 teacher | -2.9 [-8.8, +2.5] | **-9.3** [-18.0, -1.3] |
| `stock_w4_ptq_g64` minus Google `W4` QAT | -0.8 [-6.7, +5.0] | +8.0 [0.0, +16.7] |

Bold marks an interval that excludes zero. Twenty-four intervals were read and none is corrected for multiplicity; this is exploratory.

- **Both explanations are real, in about equal parts on MMLU-Pro.** Served unsnapped, Run C's master weights are 9.2 points under the teacher; the 3-bit snap takes another 10.4. On dev_math the master weights carry most of it: 14.7 points under the teacher, with 4.7 more from the snap, which is inside noise.
- **A caveat on "master weights".** They were trained to be read through the `W3` snap and were never optimized to be served as they are, so 57.1% is not a clean measure of what distillation forgot. The comparison that does not depend on this is the next one.
- **A fourth bit everywhere gives back the snap's whole share and nothing more.** `runC_w4_all` equals the unsnapped master weights (56.7% against 57.1%, 38.7% against 38.0%). On Run C's weights, bits beyond the fourth have nothing left to recover; the rest of the gap is in the weights.
- **No partial assignment is separated from `W3` at this sample size.** By point estimate, `W4` on attention alone does nothing (45.4%), and `o_proj` with `down_proj` or attention with `down_proj` gives 5.4 points on MMLU-Pro with intervals that just include zero. `W4` on the whole MLP with `W3` attention (4.099 bits) scores below `o_proj` with `down_proj` (3.599 bits) on both suites, and its valid-format rate falls to 57.3%. The order of the middle of the table is not established, and it is not monotone in bits: master weights trained for one grid do not respond additively to a mix.
- **The stock model snapped to `W4 g=64` without any training beats every Run C variant.** 63.3% and 43.3%, against 46.7% and 33.3% for Run C on the active grid, both outside noise. It is also above Run C's own unsnapped master weights on MMLU-Pro (+6.2, interval just clear of zero). It truncates as rarely as the teacher (4.7%), writes 3,526 tokens on average against Run C's 4,413, and needs 8,137 tokens per correct answer against 13,239.
- **Against the teacher and against Google's QAT:** `stock_w4_ptq_g64` is inside noise of the teacher on MMLU-Pro (-2.9) and 9.3 points under it on dev_math. It matches the Google checkpoint on MMLU-Pro and is 8.0 points above it on dev_math with the frozen scorer, an interval that touches zero. Read loosely (section 5), the stock snap, the teacher and the Google checkpoint are level on dev_math: 59.3%, 59.3% and 58.0%.
- **The cliff is between three and four bits.** Zero-shot at group size 64, the same weights score 12.1% and 1.3% at `W3` and 63.3% and 43.3% at `W4`. The distillation that ends in Run C climbs about halfway back at `W3` (46.7%, 33.3%) and leave the master weights worse than stock for any other grid.
- **On these two suites `stock_w4_ptq_g64` is above the rollout floor's bars** (dev_math 36.0%, MMLU-Pro 60.0%). IFEval and BFCL were not run on it, it is not the active grid, and at 4.250 bits it weighs 486.3 MB more than `W3 g=64`. It is not a candidate until you say so.

### 5. Diagnostic A: what Google's `W4` QAT checkpoint ends on when it does not box its answer ($0, CPU)

Script: `scripts/edgethink/unboxed_answer_audit.py`. Input: the saved dev_math completions of `google_w4a16_ct` (`artifacts/gate3_baselines/google_w4a16_ct/`). Output: `unboxed_audit.json` beside them. Nothing was generated, and the frozen scorer, which requires `\boxed{}`, was not changed.

| dev_math, 150 items | Google `W4` QAT | BF16 teacher | Run C `W3 g=64` |
|---|---:|---:|---:|
| Boxed answer read by the scorer | 80 | 123 | 107 |
| Ended by itself without `\boxed{}` | 50 | 20 | 20 |
| Truncated at 8,192 tokens | 20 | 7 | 23 |
| Correct with the frozen scorer | 53 (35.3%) | 79 (52.7%) | 50 (33.3%) |
| Unboxed completions that end on the gold answer (relaxed reader) | 34 of 50 | 10 of 20 | 5 of 20 |
| Relaxed, informational | 87 (58.0%) | 89 (59.3%) | 55 (36.7%) |

- **All 50 unboxed completions of the Google checkpoint closed the thought and wrote an answer** (962 to 7,854 tokens). None is a loop or a completion that stops mid-derivation.
- **I read the seeded sample of 15 (seed 20261203): 11 state the gold answer without `\boxed{}`, 4 state a wrong answer.** The relaxed reader gives the same verdict on all 15.

| Item | Gold | Tokens | The completion ends on | My reading |
|---|---|---:|---|---|
| dev_math-1778 | `336` | 1,675 | "The area of Carl's garden is 336 square yards." | correct, not boxed |
| dev_math-11382 | `2\sqrt{3}` | 3,391 | "The magnitude $\|z\|$ is $2\sqrt{3}$." | correct, not boxed |
| dev_math-18699 | `4 + 2\sqrt{3}` | 4,927 | `Length of AB = 4 + 2\sqrt{3}` | correct, not boxed |
| dev_math-22055 | `\frac{8\sqrt{17}}{17}` | 3,677 | `\frac{8\sqrt{17}}{17}` (or `\frac{8}{\sqrt{17}}`) | correct, not boxed |
| dev_math-19199 | `\frac{\sqrt{2(1+\sqrt{2})}}{2}` | 3,091 | `\sqrt{\frac{1 + \sqrt{2}}{2}}`, an equal form | correct, not boxed |
| dev_math-38292 | `1` | 962 | `\triangle = 1` | correct, not boxed |
| dev_math-13670 | `\frac{\pi}{4}` | 1,165 | `\theta = \frac{\pi}{4}` | correct, not boxed |
| dev_math-31683 | `512\sqrt{2}` | 3,519 | `\|T\| = 1024` | wrong answer |
| dev_math-24934 | `-1` | 2,854 | `m=1`, after calling the problem underdetermined | wrong answer |
| dev_math-8586 | `16` | 2,958 | `D = 16` | correct, not boxed |
| dev_math-3652 | `\left(\frac{a}{1-a}\right)^{2}` | 2,247 | `\frac{a}{(a-1)^2}`, a factor `a` short | wrong answer |
| dev_math-36067 | `\sqrt{13}` | 3,543 | `Final Answer: \sqrt{13}` | correct, not boxed |
| dev_math-27909 | `2520` | 6,086 | "The sum of the elements of T is 2520." | correct, not boxed |
| dev_math-27953 | `\frac{4}{15}` | 2,498 | `\frac{7}{30}` | wrong answer |
| dev_math-17832 | `3\sqrt{5} - 5` | 1,754 | "The minimum value of $\|PQ\|$ is $3\sqrt{5} - 5$." | correct, not boxed |

- **The relaxed reader** takes what the last two non-empty lines of the answer state (the line, its formulas, what follows the last "is" and the last "=") and grades it with the scorer's own answer comparison (SymPy). It can accept an intermediate value that happens to equal the gold answer, so its count is an upper estimate. On the 15 items I read it made no such mistake.
- **Reading:** the Google checkpoint's 35.3% on dev_math is mostly a format loss. Read loosely it answers 58.0%, 1.3 points under the teacher read the same way (59.3%). Its truncations (20 against 7) are the part that is not format. Run C gains only 5 items from the loose reading: its dev_math gap is in the answers, not in the box.
- **The same reading on the sweep's variants:** `stock_w4_ptq_g64` 89 of 150 (59.3%, level with the teacher), `runC_master_bf16` 68 (45.3%), `runC_w4_all` 64 (42.7%), `runC_w4_mlp` 59 (39.3%).
- **The scores of record do not change.** The scorer requires `\boxed{}`, the prompt asks for it, and every table of record keeps 35.3%.

### 6. Diagnostic B: Run C's engineering, chemistry and physics items, passed against failed ($0, CPU)

Script: `scripts/edgethink/mmlu_failure_diagnostic.py --lengths-for engineering chemistry physics`. Input: Run C's and the teacher's saved MMLU-Pro completions. Output: `lengths_by_outcome` in `artifacts/gate4/qad_g64_v4_runC/mmlu_failures.json`. p90 is the value 90% of the group does not exceed; "repeated 8-grams" is the mean share of a completion's 8-gram positions that repeat an earlier one.

| Subject | Completions of | Outcome | n | Mean tokens | Median | p90 | Truncated | Repeated 8-grams |
|---|---|---|---:|---:|---:|---:|---:|---:|
| all three (56) | Run C | passed | 21 | 2,890 | 2,372 | 4,908 | 0.0% | 16.5% |
| all three (56) | Run C | failed | 35 | 4,936 | 4,844 | 8,192 | 14.3% | 17.8% |
| all three (56) | BF16 | passed (its own) | 40 | 2,505 | 2,084 | 5,254 | 0.0% | 21.1% |
| all three (56) | BF16 | failed (its own) | 16 | 3,153 | 2,780 | 5,557 | 0.0% | 19.1% |
| all three (56) | BF16 | on the 21 Run C passed | 21 | 1,852 | 1,475 | 2,920 | 0.0% | 17.4% |
| all three (56) | BF16 | on the 35 Run C failed | 35 | 3,192 | 2,692 | 5,448 | 0.0% | 22.4% |
| engineering (19) | Run C | passed | 6 | 3,470 | 2,672 | 7,808 | 0.0% | 13.9% |
| engineering (19) | Run C | failed | 13 | 5,358 | 5,608 | 8,192 | 15.4% | 17.7% |
| engineering (19) | BF16 | passed (its own) | 14 | 3,444 | 2,638 | 6,810 | 0.0% | 22.3% |
| engineering (19) | BF16 | failed (its own) | 5 | 3,956 | 3,556 | 5,557 | 0.0% | 23.1% |
| chemistry (19) | Run C | passed | 7 | 2,222 | 1,514 | 4,889 | 0.0% | 14.5% |
| chemistry (19) | Run C | failed | 12 | 5,237 | 4,846 | 8,192 | 16.7% | 19.3% |
| chemistry (19) | BF16 | passed (its own) | 13 | 1,896 | 1,574 | 2,492 | 0.0% | 19.5% |
| chemistry (19) | BF16 | failed (its own) | 6 | 3,264 | 2,706 | 7,144 | 0.0% | 19.7% |
| physics (18) | Run C | passed | 8 | 3,039 | 2,938 | 5,435 | 0.0% | 20.3% |
| physics (18) | Run C | failed | 10 | 4,028 | 3,185 | 8,192 | 10.0% | 16.0% |
| physics (18) | BF16 | passed (its own) | 13 | 2,102 | 1,939 | 3,415 | 0.0% | 21.4% |
| physics (18) | BF16 | failed (its own) | 5 | 2,216 | 1,754 | 5,322 | 0.0% | 14.5% |

- **The misses are long, not short.** Of the 35 failed completions 3 are under 2,048 tokens and 21 are over 4,096. The failed ones average 4,936 tokens against 2,890 for the passed ones.
- **Most are not truncations.** 5 of 35 hit the 8,192-token limit (14.3%); the teacher truncates none of the 56. The other 30 end by themselves on a wrong letter: 21 are longer or more repetitive than 90% of the teacher's completions, 9 are of ordinary length.
- **They are the items the teacher also finds long.** On the 35 items Run C fails, the teacher writes 3,192 tokens on average, against 1,852 on the 21 Run C passes. Run C spends about 1.5 times the teacher's tokens on them and still ends wrong. The teacher misses 14 of the 35 itself.
- **Repetition does not separate passed from failed** (16.5% against 17.8%), and Run C repeats no more than the teacher.
- **Reading:** these are multi-step calculations that drift and run long. They are not quick knowledge slips, and the token limit explains one miss in seven.

### 7. Compute and spend

| Job | Hardware | Running seconds | Cost |
|---|---|---:|---:|
| Copy of the master weights, Volume to bucket (`edgethink-stage-bucket`) | Modal, 4 CPU, 8 GiB | 97.2 s of function time | $0.26 on Modal's bill |
| Block hashes of the Volume file (`edgethink-block-hashes`) | Modal, 2 CPU | about 150 s | under $0.01 |
| `sweep1`, three variants | Hugging Face Jobs, 1 x `rtx-pro-6000` | 1,345 | $1.03 |
| `sweep2`, four variants | Hugging Face Jobs, 1 x `rtx-pro-6000` | 1,664 | $1.27 |
| **Total** | | **3,009 GPU seconds (0.84 GPU-hours)** | **about $2.56**, of which $2.30 on Hugging Face |

- **Against the plan of about 15 minutes and $1.50:** the two jobs ran side by side from 18:22Z to 18:56Z, 34 minutes of wall-clock, and cost $2.30. A variant takes 6 to 9 minutes (100 to 170 s for the server, 220 to 300 s for the prompts, the rest for snapping and copying), not the 2 to 3 minutes the plan assumed. I said so before launching.
- **Modal to date: $67.29 billed** (`modal billing report`, read at 19:00Z; the last hour may be incomplete), about **$132.71 of the $200 of credit left**.
- **Hugging Face Jobs to date: about $4.70** ($1.77 on H200 for Gate 2, $2.93 on `rtx-pro-6000`). By that arithmetic about **$147.07 of the 150 credits** is left; I could not read the balance from the account.
- **Modal Volume:** about 222.3 GiB after deleting `checkpoint-2000`, by arithmetic from 251.6.

### 8. Deviations and loose ends

- **Time and cost** were about twice the plan's (section 7).
- **The staging route changed** from a workstation upload to a Modal container, on your instruction, and a Modal secret with the Hugging Face token now exists (section 2).
- **Seeds:** per-row seeds as in the frozen requests, not one seed 0 for every row.
- **`stock_w4_ptq_g64` snaps 258 of the stock file's 2,130 tensors.** The 54 unused `k_proj`, `v_proj` and `k_norm` tensors of layers 24 to 41 are not in the module manifest and stay BF16, as they do in every export so far.
- **The mixed variants were never trained on their grids.** Each is Run C's `W3` master weights read through another grid. A model distilled on a mixed grid could land elsewhere; this sweep does not say where.
- **The relaxed reader** of section 5 was written today, after the Google checkpoint's scores were known. It decides nothing.
- **Commits from here on carry no `Co-Authored-By` trailer,** on your instruction. Earlier history is left as it is.

### 9. Verification

- `python -m pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log`: 466 passed, 2 skipped (both need Halo importable).
- `python scripts/edgethink/gate12_probe.py check-env` on the workstation: 13 pass, 1 fail (`whitehalo_1_3_0`, not installed here), 1 skip, as before.
- No Modal container and no Hugging Face job is running (`modal container list` empty, `hf jobs ps` empty), checked after the last job.
- `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore` and `base_commit` are unchanged; `final_review` is false; `precision_grid` and `paths.path_c` in the manifest are untouched; nothing was pushed to `public`.

### 10. For the research lead

1. **Run C's miss has two causes of about equal size on MMLU-Pro, and mostly one on dev_math.** The master weights drifted from the teacher (-9.2 and -14.7 points), and the 3-bit snap costs 10.4 more on MMLU-Pro and 4.7 on dev_math.
2. **Mixed precision on Run C's weights is not the fix.** The most it can return is the snap's share: `W4` everywhere reaches 56.7% and 38.7%, still under the 60.0% floor on MMLU-Pro. No cheaper assignment is separable from `W3` on 240 and 150 items.
3. **The strongest quantized checkpoint in hand was never trained:** the stock model at `W4 g=64`, 63.3% and 43.3%, 4.250 bits per weight. It clears the two floor bars it was tested on. A `W3` or mixed scheme has to beat it per megabyte to justify the training.
4. **Google's `W4` QAT is not weak at math; it does not box.** 34 of its 50 unboxed answers are right. The format bar, not capability, puts it at 35.3%.
5. **Run C's STEM misses are long derivations that end wrong** (4,936 tokens against 2,890 for passes), one in seven truncated.
6. **Open decisions, all yours:** whether to keep `W3 g=64` as the locked grid, whether to evaluate `stock_w4_ptq_g64` on IFEval and BFCL (about $0.40 on `rtx-pro-6000`), and whether further `W3` distillation should start from stock with a larger QA share. I changed no grid, no floor and no path.

## Clean-stock sweep: clipped scales, group size 32 and a fourth bit on the stock model; the `W4` snap on all four suites; Google's `W4` bits per weight

- **Timestamp:** 2026-12-03. The three jobs ran from 20:44:40Z to 21:10:08Z; this entry was written at about 21:35Z.
- **Commits:** `d6622e6d` (the clipped-scale snap, group size 32, the three jobs' variants). This entry is committed with the report, the two CPU diagnostics, the size audit and the manifest.
- **Result:** All seven variants ran and passed as jobs. **No zero-shot `W3` or mostly-`W3` snap of the stock model comes near the `W4` snap.** The best uniform `W3` is `stock_w3_mse_g32` at 45.8% on MMLU-Pro and 1.3% on dev_math; the best mixed grid is `stock_w4_attn_down` at 49.2% and 32.0%, level with distilled Run C and 14.2 and 11.3 points under `stock_w4_ptq_g64`, both outside noise. **Clipped scales help at no cost in bytes:** 12.1% to 32.9% on MMLU-Pro at `W3 g=64`. **`stock_w4_ptq_g64` now has all four suites and meets every bar of the rollout floor** (dev_math 43.3%, IFEval 79.4%, MMLU-Pro 63.3%, BFCL 86.3%, no stutter). Google's `W4` QAT checkpoint is 4.500 bits per weight on our 258 decoder linears, as assumed, and packs 85 more linears than we do. No grid was changed and no training was run.
- **What this is and is not:** a diagnostic without training. The active grid stays `W3 g=64` with absmax scales on all 258 decoder linears; `precision_grid`, `paths.path_c`, the launchers' lock and `gate5_rollout_floor` are unchanged. Group size 32 and clipped scales exist in the diagnostic snap only. No variant is a candidate checkpoint: each was written to a job's disk, served once and deleted. One seed per variant, 240 and 150 prompts, so a difference of 6 points on MMLU-Pro or 8 on dev_math is inside sampling noise.
- **Workspace:** `hf auth whoami` gave `johannn05`; the three jobs ran in the personal namespace (the runner never passes `--namespace`) with the private bucket `johannn05/edgethink-runs` as their only mount, read back as private before each upload. The stock weights came from the Hub inside each job (`google/gemma-4-E4B-it@4ecc2ba6`); nothing of gigabyte size passed through the workstation. Modal was not used: its bill is unchanged at $67.28. Sealed MATH-500 and AIME were not read, uploaded or evaluated. Nothing under `reference/` left the workstation.

### 1. The clipped-scale snap and group size 32 (no GPU)

- **`snap_weight_clipped`** (`quantization/mixed_precision.py`; `snap_by_kind.py --calibration mse`) picks each group's scale from nine candidates, 0.60 to 1.00 of the group's absmax in steps of 0.05. A candidate scale is `factor * absmax / q_max`, clamped below at the quantizer's `SCALE_CLAMP_MIN` and cast to BF16 as the quantizer stores it. Codes are rounded to nearest even against the stored scale and clamped to `[-q_max, q_max]`. The candidate whose BF16 product `codes * scale` has the smallest squared error against the weight wins, the larger factor on a tie; an all-zero group keeps factor 1 and zero codes. Rows are searched 1,024 at a time.
- **Factor 1 alone is the quantizer's snap, byte for byte** (a test compares codes, scales and snapped weights with `snap_weight` at both bit widths and both of its group sizes). A second test checks the search against a version written group by group.
- **Group size 32** is accepted by the diagnostic snap, the size planner and the sweep runner. `quantization/ste.py` is untouched and still refuses it, and a test says so. `rtn` on a group size the quantizer has still calls the quantizer's own `snap_weight`.
- **Every snapped tensor is checked as before:** largest code, at most 7 or 15 distinct values per group, and each written file read back and compared byte for byte. `snap_report.json` gains, per module kind, the squared error against absmax scales, the factors chosen, and the clamped-init share of section 6.
- **The sweep configuration** (`configs/edgethink/snap_sweep.json`) gains seven stock variants in three jobs. A variant may name its group size, its calibration and the suites it answers; a job refuses a requests file of other suites, so the IFEval and BFCL job cannot be sent the math prompts.
- **Review before the results were read:** an independent reviewer checked the snap against a float64 search on 196,608 groups (no mismatch) and the pairing in the report and both diagnostics. It found no defect there and three small ones elsewhere, all fixed in this commit: the packed size a `g=32` snap report gave was measured against `W3 g=32` instead of the active grid, two clipping factors equal at two decimals were counted as one, and a refused request selection left a file behind.

### 2. The three jobs (Hugging Face Jobs, `rtx-pro-6000`)

| Job | Variants | Requests each | Running seconds | Cost | Variant seconds |
|---|---|---:|---:|---:|---|
| `stock_cliff_a` (`6b11d4bbeac0109646aca7c7`) | `stock_w3_mse_g64`, `stock_w3_ptq_g32`, `stock_w3_mse_g32` | 390 | 1,431 | $1.09 | 572.5, 411.5, 440.8 |
| `stock_cliff_b` (`6b11d4c0eac0109646aca7cd`) | `stock_w4_o_down`, `stock_w4_attn_down`, `stock_w4_mlp` | 390 | 1,323 | $1.01 | 547.2, 375.6, 394.9 |
| `stock_w4_ret` (`6b11d4c29a452457e1862a43`) | `stock_w4_ptq_g64_ifeval_bfcl` | 320 | 272 | $0.21 | 267.1 |

- **Commands:** `python scripts/edgethink/hf_jobs_snap_sweep.py --bucket johannn05/edgethink-runs --job <job> --requests <file> --sanity artifacts/generation/sanity.json --submit --wait`, with `artifacts/generation/snap_sweep/requests.jsonl` (390 rows) for the first two and `requests_ifeval_bfcl.jsonl` (320 rows) for the third. The two files together are the 710 frozen retention requests, row for row. Each was dry-run first.
- **Every variant:** all requests answered, none failed, no prompt-token mismatch, 258 of 258 layers on their grid, every file read back identical. A clipped snap of the 258 layers took 30 s on the GPU.
- **Sampling** is the frozen one: Hub chat template, temperature 1.0, top_p 0.95, top_k 64, 8,192 new tokens, per-row seeds.

### 3. Results: uniform `W3` and mostly-`W3` grids on the stock model

Frozen scorers (`score_mmlu_pro`, `score_dev_math`, grader `sympy`). "Relaxed" is the informational reading of section 5 of the previous entry and changes no score. `w3_ptq_g64` is the Gate 3 baseline of 2 December, not regenerated.

| Checkpoint | Grid | Scales | bpw, decoder linears | MB against `W3 g=64` | MMLU-Pro | eng / chem / phys | dev_math | Relaxed (info) | A(1024) | A(2048) | Valid format | Mean tokens | Mean tokens, correct / incorrect | Tokens per correct | Truncated | Stutters |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 teacher | none | – | 16.000 | +6,200.0 | 66.2% | 14 / 13 / 13 | 52.7% | 59.3% | 5.3% | 20.0% | 82.0% | 3,417 | 2,945 / 3,941 | 6,488 | 4.7% | 0 |
| Google `W4` QAT | its own QAT, g=32 | minmax | 4.500 | +607.8 | 64.2% | 13 / 13 / 13 | 35.3% | 58.0% | 5.3% | 14.0% | 53.3% | 3,905 | 2,897 / 4,455 | 11,052 | 13.3% | 0 |
| Run C `W3 g=64` (distilled) | active grid | absmax | 3.250 | +0.0 | 46.7% | 6 / 7 / 8 | 33.3% | 36.7% | 6.7% | 13.3% | 71.3% | 4,413 | 2,964 / 5,137 | 13,239 | 15.3% | 0 |
| `w3_ptq_g64` (stock, active grid) | `W3 g=64` | absmax | 3.250 | +0.0 | 12.1% | 0 / 1 / 1 | 1.3% | 4.7% | 0.7% | 0.7% | 14.7% | 4,140 | 2,622 / 4,161 | 310,506 | 8.0% | 22 |
| `stock_w3_mse_g64` | `W3 g=64` | clipped | 3.250 | +0.0 | 32.9% | 8 / 4 / 6 | 8.7% | 11.3% | 1.3% | 5.3% | 30.0% | 5,812 | 2,693 / 6,108 | 67,061 | 33.3% | 0 |
| `stock_w3_ptq_g32` | `W3 g=32` | absmax | 3.500 | +121.6 | 20.4% | 2 / 3 / 0 | 1.3% | 10.7% | 0.0% | 0.0% | 7.3% | 4,958 | 3,894 / 4,973 | 371,880 | 13.3% | 20 |
| `stock_w3_mse_g32` | `W3 g=32` | clipped | 3.500 | +121.6 | 45.8% | 5 / 7 / 5 | 1.3% | 17.3% | 0.0% | 0.7% | 8.7% | 5,344 | 2,338 / 5,385 | 400,795 | 32.7% | 0 |
| `stock_w4_o_down` | `W4` on o, down; `W3` rest | absmax | 3.599 | +169.7 | 34.6% | 4 / 3 / 5 | 8.7% | 18.0% | 0.0% | 2.7% | 26.7% | 5,215 | 3,402 / 5,387 | 60,172 | 24.7% | 8 |
| `stock_w4_attn_down` | `W4` on q/k/v/o, down; `W3` on gate, up | absmax | 3.684 | +211.0 | 49.2% | 7 / 6 / 10 | 32.0% | 46.7% | 4.0% | 13.3% | 55.3% | 4,353 | 2,674 / 5,144 | 13,604 | 13.3% | 0 |
| `stock_w4_mlp` | `W4` on gate/up/down; `W3` on q/k/v/o | absmax | 4.099 | +412.9 | 41.7% | 5 / 5 / 6 | 9.3% | 19.3% | 2.0% | 6.7% | 36.0% | 4,847 | 2,033 / 5,137 | 51,931 | 16.0% | 0 |
| `stock_w4_ptq_g64` (safety net) | `W4 g=64` | absmax | 4.250 | +486.3 | 63.3% | 8 / 13 / 15 | 43.3% | 59.3% | 4.0% | 14.7% | 67.3% | 3,526 | 2,952 / 3,965 | 8,137 | 4.7% | 0 |

Paired differences in points, variant minus the column's checkpoint, with a 95% bootstrap interval over items (10,000 draws). Bold means the interval excludes zero. Forty-eight intervals, none corrected for multiplicity.

| Variant | Suite | minus BF16 | minus `stock_w4_ptq_g64` | minus `w3_ptq_g64` | minus Run C |
|---|---|---:|---:|---:|---:|
| `stock_w3_mse_g64` | MMLU-Pro | **-33.3 [-40.4, -26.2]** | **-30.4 [-37.9, -23.3]** | **+20.8 [+13.8, +27.9]** | **-13.8 [-20.8, -6.7]** |
| `stock_w3_mse_g64` | dev_math | **-44.0 [-52.7, -34.7]** | **-34.7 [-43.3, -26.0]** | **+7.3 [+3.3, +12.0]** | **-24.7 [-33.3, -16.7]** |
| `stock_w3_ptq_g32` | MMLU-Pro | **-45.8 [-53.3, -38.8]** | **-42.9 [-50.4, -35.4]** | **+8.3 [+2.9, +13.8]** | **-26.2 [-33.3, -19.2]** |
| `stock_w3_ptq_g32` | dev_math | **-51.3 [-59.3, -42.7]** | **-42.0 [-50.0, -34.7]** | +0.0 [-2.7, +2.7] | **-32.0 [-40.0, -24.7]** |
| `stock_w3_mse_g32` | MMLU-Pro | **-20.4 [-27.1, -13.8]** | **-17.5 [-24.2, -10.8]** | **+33.8 [+26.7, +40.8]** | -0.8 [-7.5, +5.8] |
| `stock_w3_mse_g32` | dev_math | **-51.3 [-59.3, -43.3]** | **-42.0 [-50.0, -34.7]** | +0.0 [-2.7, +2.7] | **-32.0 [-39.3, -24.7]** |
| `stock_w4_o_down` | MMLU-Pro | **-31.7 [-38.8, -24.6]** | **-28.7 [-35.8, -21.7]** | **+22.5 [+15.8, +29.2]** | **-12.1 [-19.2, -5.4]** |
| `stock_w4_o_down` | dev_math | **-44.0 [-52.7, -35.3]** | **-34.7 [-42.7, -26.7]** | **+7.3 [+3.3, +12.0]** | **-24.7 [-32.7, -16.7]** |
| `stock_w4_attn_down` | MMLU-Pro | **-17.1 [-23.3, -10.8]** | **-14.2 [-20.4, -7.9]** | **+37.1 [+30.0, +44.2]** | +2.5 [-4.2, +9.2] |
| `stock_w4_attn_down` | dev_math | **-20.7 [-29.3, -12.0]** | **-11.3 [-19.3, -3.3]** | **+30.7 [+23.3, +38.0]** | -1.3 [-10.0, +7.3] |
| `stock_w4_mlp` | MMLU-Pro | **-24.6 [-31.7, -17.9]** | **-21.7 [-28.7, -15.0]** | **+29.6 [+22.9, +36.2]** | -5.0 [-12.5, +2.1] |
| `stock_w4_mlp` | dev_math | **-43.3 [-52.0, -34.0]** | **-34.0 [-42.7, -25.3]** | **+8.0 [+4.0, +12.7]** | **-24.0 [-32.0, -16.0]** |

What the clipped search did to the weights:

| Variant | Module kind | Groups | Squared error against absmax | Relative squared error, absmax to clipped | Mean factor | Groups clipped | At the 0.60 floor | Scale back from a clamped init |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `stock_w3_mse_g64` | all 258 | 60,784,640 | -33.3% | 0.0717 to 0.0478 | 0.751 | 99.9% | 5.7% | 85.1% |
| `stock_w3_mse_g64` | q_proj | 4,014,080 | -33.5% | 0.0737 to 0.0490 | 0.748 | 99.9% | 6.2% | 86.2% |
| `stock_w3_mse_g64` | k_proj | 573,440 | -33.6% | 0.0842 to 0.0559 | 0.741 | 99.9% | 7.9% | 86.0% |
| `stock_w3_mse_g64` | v_proj | 573,440 | -32.8% | 0.0793 to 0.0534 | 0.745 | 99.9% | 6.7% | 87.7% |
| `stock_w3_mse_g64` | o_proj | 4,014,080 | -33.0% | 0.0628 to 0.0421 | 0.758 | 99.9% | 4.0% | 85.5% |
| `stock_w3_mse_g64` | gate_proj | 17,203,200 | -33.4% | 0.0724 to 0.0482 | 0.750 | 99.9% | 5.7% | 84.9% |
| `stock_w3_mse_g64` | up_proj | 17,203,200 | -33.3% | 0.0712 to 0.0475 | 0.751 | 99.9% | 5.5% | 86.6% |
| `stock_w3_mse_g64` | down_proj | 17,203,200 | -33.3% | 0.0729 to 0.0486 | 0.750 | 99.9% | 5.9% | 83.2% |
| `stock_w3_mse_g32` | all 258 | 121,569,280 | -25.4% | 0.0565 to 0.0421 | 0.823 | 97.8% | 0.1% | 85.3% |
| `stock_w3_mse_g32` | q_proj | 8,028,160 | -25.4% | 0.0576 to 0.0430 | 0.823 | 97.8% | 0.2% | 85.8% |
| `stock_w3_mse_g32` | k_proj | 1,146,880 | -24.9% | 0.0638 to 0.0479 | 0.820 | 98.0% | 0.2% | 85.9% |
| `stock_w3_mse_g32` | v_proj | 1,146,880 | -24.7% | 0.0615 to 0.0463 | 0.822 | 97.9% | 0.2% | 86.3% |
| `stock_w3_mse_g32` | o_proj | 8,028,160 | -25.8% | 0.0511 to 0.0380 | 0.826 | 97.6% | 0.1% | 85.5% |
| `stock_w3_mse_g32` | gate_proj | 34,406,400 | -25.4% | 0.0569 to 0.0424 | 0.823 | 97.8% | 0.2% | 85.2% |
| `stock_w3_mse_g32` | up_proj | 34,406,400 | -25.4% | 0.0562 to 0.0419 | 0.824 | 97.8% | 0.1% | 85.8% |
| `stock_w3_mse_g32` | down_proj | 34,406,400 | -25.3% | 0.0572 to 0.0427 | 0.823 | 97.8% | 0.2% | 84.7% |

- **Uniform `W3` without training is far under every bar.** On the active grid with absmax scales the stock model scores 12.1% and 1.3% and stutters 22 times. No uniform `W3` snap reaches 50% on MMLU-Pro or 10% on dev_math.
- **Clipped scales are a real gain at no cost in bytes.** At `g=64` they take MMLU-Pro from 12.1% to 32.9% and dev_math from 1.3% to 8.7%, both outside noise, and the stutters go to zero. The completions get longer: a third of the dev_math ones run into the token limit.
- **MMLU-Pro follows the weight error across the four uniform snaps:** relative squared error 0.0717, 0.0565, 0.0478 and 0.0421 for absmax `g=64`, absmax `g=32`, clipped `g=64` and clipped `g=32`, and 12.1%, 20.4%, 32.9% and 45.8% in the same order. Clipping at `g=64` (no bytes) does more than halving the group (+121.6 MB) on these point estimates; that pair was not tested against each other.
- **dev_math does not follow it.** `stock_w3_mse_g32` has the smallest weight error of the four and matches distilled Run C on MMLU-Pro (-0.8 points, inside noise), yet it boxes an answer on 8.7% of the math items and scores 1.3%. Read loosely it is at 17.3%. Its failure on math is the answer format and the length, and distillation is what fixed those in Run C.
- **The search is uniform across module kinds** (32.8% to 33.6% less squared error at `g=64`), so it does not single out a kind. At `g=64`, 5.7% of the groups took the smallest factor offered, 0.60: a grid reaching lower would gain a little more there. At `g=32` that share is 0.1%.
- **On the stock model the attention projections are what a fourth bit is for.** `W4` on q/k/v/o and down (3.684 bpw, +211.0 MB) scores 49.2% and 32.0%. `W4` on o and down alone scores 34.6% and 8.7%; `W4` on the whole MLP, at nearly twice the bytes (+412.9 MB), scores 41.7% and 9.3%. These three were not tested against each other, but the gaps to `stock_w4_attn_down` on dev_math are 23 points.
- **`stock_w4_attn_down` without training is level with Run C after its distillation** (+2.5 and -1.3 points, both inside noise), at 211 MB more. It is still 14.2 and 11.3 points under `stock_w4_ptq_g64`, outside noise, and under the rollout floor on both suites.
- **Run C's weights answered differently.** On them `W4` on attention alone did nothing (45.4% against 46.7%). Those weights were trained through the `W3` grid, so which kinds a fourth bit helps depends on whether the weights have adapted to three.
- **None of the six is a shortcut.** Every one is below the `W4` snap on both suites, outside noise, and the cheapest route to its level by snapping alone is the full fourth bit.

### 4. `stock_w4_ptq_g64` on all four suites

Scored with `run_retention_eval.py --completions-from` on the 710 completions: 390 from `sweep2` (previous entry) and 320 from `stock_w4_ret`, put back in the order of the frozen requests. Grader `sympy`.

| Checkpoint | dev_math | IFEval | MMLU-Pro non-math | BFCL tool use | Stutters | Every bar met |
|---|---:|---:|---:|---:|---:|---|
| Rollout floor (Gate 5) | 36.0% | 74.0% | 60.0% | 79.0% | 0 | |
| `stock_w4_ptq_g64` | 43.3% | 79.4% | 63.3% | 86.3% | 0 | yes |
| BF16 teacher | 52.7% | 79.4% | 66.2% | 83.1% | 0 | yes |
| Google `W4` QAT | 35.3% | 83.8% | 64.2% | 83.8% | 0 | no |
| `w3_ptq_g64` | 1.3% | 40.0% | 12.1% | 34.4% | 28 | no |
| Run C `W3 g=64` | 33.3% | 74.4% | 46.7% | 84.4% | 0 | no |

- **It meets every bar of the rollout floor and does not stutter.** It is the only quantized checkpoint in hand that does. IFEval is 72.5% with thinking on and 86.3% with it off; BFCL's structural format rate is 95.0%.
- **Against the teacher** it keeps 100.0% of IFEval, 95.6% of MMLU-Pro, 103.8% of BFCL and 82.3% of dev_math. The 95% relative-retention check of `run_retention_eval.py` therefore flags dev_math, as it does for every quantized checkpoint so far. Read loosely, its dev_math is level with the teacher's (89 of 150 for both): the gap is in boxing, 67.3% valid format against 82.0%.
- **It is not on the active grid.** At 4.250 bpw it weighs 486.3 MB more than `W3 g=64` packed. The floor is read here for information; `gate5_rollout_floor` is unchanged and no rollout was generated.
- **One thing not verified:** the two jobs snapped the same pinned file with the same code and settings, and the snap is deterministic, but no digest of the snapped weights was recorded in either job to prove the two are byte-identical.

### 5. Google's `W4` QAT checkpoint: what is quantized, and bits per weight on one denominator ($0, metadata only)

`scripts/edgethink/precision_audit.py fetch` read the file list, the safetensors header and `config.json` of `google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa` and of the stock model: names, dtypes, shapes and byte counts, and no weight. `table` counts bits from those and from the module manifest.

- **Scheme, from `quantization_config`:** compressed-tensors `pack-quantized`, 4-bit signed integers, symmetric, `strategy: group` with `group_size: 32`, observer `memoryless_minmax`, static. Codes are stored eight to an int32 word, scales in BF16, one per group; no zero point is stored.
- **What is quantized:** 343 linears, 3,972,792,320 weights. They are our 258 decoder linears, every one of them, at the stock shapes, plus 85 we keep in BF16: 42 `per_layer_input_gate`, 42 `per_layer_projection` and `per_layer_model_projection` (82,575,360 weights). The vision and audio towers are on its ignore list (250 modules), as they are frozen in ours.
- **On our 258 linears it is exactly 4.500 bits per weight**, 2,188.2 MB packed, 607.8 MB over `W3 g=64`. The figure used for it in the previous entry was an assumption; it is now measured.

| Checkpoint or grid | Quantized linears | Quantized weights | bpw, 258 decoder linears | Packed MB, same 258 | MB against `W3 g=64` | bpw, text model | bpw, with vision and audio | Packed MB, whole model |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 0 | 0 | 16.000 | 7,780.4 | +6,200.0 | 16.000 | 16.000 | 15,882.2 |
| Google W4 QAT | 343 | 3,972,792,320 | 4.500 | 2,188.2 | +607.8 | 9.883 | 10.247 | 10,171.3 |
| W3 g=128 | 258 | 3,890,216,960 | 3.125 | 1,519.6 | -60.8 | 9.294 | 9.693 | 9,621.4 |
| W3 g=64 | 258 | 3,890,216,960 | 3.250 | 1,580.4 | +0.0 | 9.359 | 9.754 | 9,682.2 |
| W3 g=32 | 258 | 3,890,216,960 | 3.500 | 1,702.0 | +121.6 | 9.489 | 9.876 | 9,803.7 |
| w4_o_down | 258 | 3,890,216,960 | 3.599 | 1,750.1 | +169.7 | 9.541 | 9.925 | 9,851.9 |
| w4_attn_down | 258 | 3,890,216,960 | 3.684 | 1,791.4 | +211.0 | 9.585 | 9.967 | 9,893.2 |
| w4_mlp | 258 | 3,890,216,960 | 4.099 | 1,993.3 | +412.9 | 9.801 | 10.170 | 10,095.0 |
| W4 g=64 | 258 | 3,890,216,960 | 4.250 | 2,066.7 | +486.3 | 9.880 | 10.244 | 10,168.4 |

- **The denominators:** the first two size columns count the same 258 linears for every row. "Text model" adds the embeddings, per-layer embeddings, norms and the tied output embedding once, all BF16; the last two columns add the vision and audio towers. Google's counts include 970 buffer elements (layer scalars, clipping ranges) the module manifest omits.
- **Whole-model sizes are close because the embeddings dominate.** About 3.49 billion of the 7.94 billion parameters are embeddings held in BF16 (7.0 GB). Against that, `W4 g=64` is 486 MB over `W3 g=64` in a packed model of 9.68 GB: 5.0% more. Google's scheme and our `W4 g=64` land within 3 MB of each other: it uses a quarter of a bit more per weight for scales and packs the 85 per-layer linears we leave in BF16.
- **Serialized today:** Google's `model.safetensors` is 11,513,861,828 bytes. That is the 10,171.3 MB of the table plus a second copy of the tied output embedding (1,342,177,280 bytes) and 0.4 MB of headers and stored shapes. The stock file is 15,992,595,884 bytes. Our checkpoints are BF16 on disk, snapped and not packed: 15,882,477,500 bytes for a trainer save of the model class (Run C's master weights), and the stock file's size for a diagnostic snap of it, which keeps the 54 unused `k_proj`, `v_proj` and `k_norm` tensors of layers 24 to 41 that Google's file also drops. No packed export of ours exists yet, so every packed size of ours in this log is arithmetic.

### 6. Scale policy if a clipped `W3` grid were trained

- **The quantizer stores no scale.** `STEQuantizedLinear` computes each group's scale from the absmax of the master weight on every forward (`compute_group_scales`), the checkpoint holds master weights only, and `export_w3_ptq.py` snaps with the same dynamic absmax. vLLM receives BF16 weights and has no notion of a scale.
- **So a clipped scale survives in an export and in vLLM, and not in training.** Whatever the export writes, vLLM serves; the sweep's clipped variants prove that route. Under training the scale is recomputed from the weights at every step.
- **Clamping the initial master weights to `+-q_max * scale` gives the clipped scale back for most groups, not all.** The snap measures it on every group: 85.1% at `g=64` and 85.3% at `g=32` on the stock weights. In the others the scale read back is one BF16 step away, because `q_max * scale` has more significant bits than BF16 holds and the clamped maximum is rounded. A test pins this with the quantizer's own `snap_weight`: most groups, not all, never more than one step, and the snapped group is identical exactly where the scale is.
- **It does not hold after step 0 either way.** With dynamic absmax nothing clips: the largest weight of a group is free to move with its gradient, and the scale moves with it. A run started from clamped weights is a run on absmax scales from a different starting point.
- **Training on clipped scales would need stored per-group scales:** a scale buffer and a clipped straight-through estimator in `quantization/ste.py`, the scales in the checkpoint and on resume, and `export_w3_ptq.py` snapping with them. That changes the quantizer's definition and the checkpoint format. It was not done and needs your approval and a logged deviation first.

### 7. Paired STEM cells and lengths by correctness ($0, CPU, archived completions)

Run C against the BF16 teacher on the 56 engineering, chemistry and physics items of MMLU-Pro (`mmlu_failure_diagnostic.py --lengths-for engineering chemistry physics`). Items per cell:

| Subject | both_pass | bf16_only_pass | run_only_pass | both_fail |
|---|---:|---:|---:|---:|
| engineering | 5 | 9 | 1 | 4 |
| chemistry | 6 | 7 | 1 | 5 |
| physics | 8 | 5 | 0 | 5 |
| all | 19 | 21 | 2 | 14 |

Completion tokens of both checkpoints inside each cell, all three subjects together:

| Cell | n | Completions of | Mean tokens | Median | p90 | Truncated |
|---|---:|---|---:|---:|---:|---:|
| both_pass | 19 | BF16 | 1,693 | 1,475 | 2,920 | 0.0% |
| both_pass | 19 | Run C | 2,704 | 2,372 | 4,908 | 0.0% |
| bf16_only_pass | 21 | BF16 | 3,239 | 2,584 | 5,448 | 0.0% |
| bf16_only_pass | 21 | Run C | 5,029 | 5,149 | 8,192 | 14.3% |
| run_only_pass | 2 | BF16 | 3,363 | 3,363 | 5,557 | 0.0% |
| run_only_pass | 2 | Run C | 4,652 | 4,652 | 7,808 | 0.0% |
| both_fail | 14 | BF16 | 3,122 | 2,780 | 5,322 | 0.0% |
| both_fail | 14 | Run C | 4,797 | 4,810 | 8,192 | 14.3% |

- **Run C is longer than the teacher in every cell,** by about 1,000 tokens where both pass and 1,700 to 1,800 where Run C fails.
- **The 21 items Run C loses are ones the teacher also works longer on** (3,239 tokens against 1,693 where both pass). On them Run C averages 5,029 tokens and 3 of the 21 are truncated.
- **Truncation is confined to Run C's failures:** 14.3% in both cells where it fails, none where it passes, none for the teacher anywhere.

dev_math, 150 items: completion tokens of the correct and the incorrect completions, by the frozen scorer and by the relaxed reading (`unboxed_answer_audit.py`). Each cell is `n: mean / median`.

| Checkpoint | Strict correct | Strict incorrect | Relaxed correct | Relaxed incorrect |
|---|---:|---:|---:|---:|
| BF16 teacher | 79: 2,945 / 2,465 | 71: 3,941 / 3,543 | 89: 2,974 / 2,506 | 61: 4,063 / 3,543 |
| Concise BF16 | 84: 2,182 / 1,983 | 66: 4,284 / 4,084 | 88: 2,184 / 1,983 | 62: 4,417 / 4,154 |
| Google `W4` QAT | 53: 2,897 / 2,477 | 97: 4,455 / 3,867 | 87: 3,024 / 2,723 | 63: 5,122 / 4,722 |
| `stock_w4_ptq_g64` | 65: 2,952 / 2,607 | 85: 3,965 / 3,513 | 89: 2,950 / 2,607 | 61: 4,367 / 3,851 |
| Run C `W3 g=64` | 50: 2,964 / 2,778 | 100: 5,137 / 5,230 | 55: 3,147 / 3,255 | 95: 5,146 / 5,623 |

- **Correct completions are the same length for every checkpoint** on the plain prompt, 2,900 to 3,000 tokens on average. Incorrect ones are longer everywhere.
- **Run C's incorrect completions are the longest** (5,137 mean, 5,230 median), and there are 100 of them.
- **The relaxed reading moves counts, not lengths.** Google's `W4` QAT gains 34 correct and `stock_w4_ptq_g64` 24, and their correct completions stay near 3,000 tokens.

### 8. Compute and credit

| Job | Hardware | Running seconds | Cost |
|---|---|---:|---:|
| `stock_cliff_a`, three variants | Hugging Face Jobs, 1 x `rtx-pro-6000` | 1,431 | $1.09 |
| `stock_cliff_b`, three variants | Hugging Face Jobs, 1 x `rtx-pro-6000` | 1,323 | $1.01 |
| `stock_w4_ret`, one variant | Hugging Face Jobs, 1 x `rtx-pro-6000` | 272 | $0.21 |
| **Total** | | **3,026 GPU seconds (0.84 GPU-hours)** | **$2.31** |

- **Against the plan of 25 to 30 minutes and $2.30 to $2.60:** 25.5 minutes of wall-clock and $2.31.
- **Modal: $67.28 billed to date** (`modal billing report --start 2026-12-01 --end 2026-12-04 --resolution d --json`, read at 21:17Z): $12.67 on 2 December and $54.62 on 3 December. The same before and after this round, so this round cost nothing there. About **$132.72 of the $200 of credit** is left. The earlier entry's $67.29 was the same report rounded per day.
- **Hugging Face Jobs, all eleven jobs of the account** (`hf jobs ps -a`, each inspected): 6,862 seconds on `rtx-pro-6000` at $2.75/h, **$5.24**, in seven jobs (concise BF16 342 s, Google `W4` 485 s, `sweep1` 1,345 s, `sweep2` 1,664 s and the three above). Four H200 jobs for Gate 2 on 2 December: the two trainer jobs report 243 s and 369 s, the two cancelled server jobs report no duration, and this log's own measurement of all four is 1,272 s, $1.77.
- **Balance:** the account is prepaid and its billing period ends on 2027-01-01 (`whoami-v2`). The API exposes no balance and no expiry date for the credits, so the remainder is arithmetic: about **$144.76 of the 150 credits** if the H200 jobs went to the first $10 as assumed before, about $142.99 if they did not. The billing page is authoritative.
- **Nothing is running:** `hf jobs ps` and `modal container list` are both empty.

### 9. Deviations and loose ends

- **`d6622e6d` was committed before the full test suite had finished.** I read an exit file left by an earlier run. The commit stayed local until the suite passed (481 passed, 2 skipped) and was pushed, and the jobs were submitted, only after that.
- **The snap reports the two `g=32` jobs wrote say `added_packed_bytes: 0`,** measured against `W3 g=32`. The table uses the report's figure against the active grid, +121.6 MB, and the snap now writes that.
- **No digest ties the two `W4` snaps together** (section 4).
- **`w3_ptq_g64` is the Gate 3 run of 2 December,** generated from the export of the stock model, not by the diagnostic snap. The two paths give the same snapped weights for the 258 layers by test, but it was not rerun today.
- **The clipping grid stops at 0.60,** and 5.7% of the `g=64` groups sit on that edge.
- **The relaxed reading** remains informational; the frozen scorer is unchanged.
- **The Modal secret `edgethink-hf-token` is kept,** as instructed. It was not used in this round.
- **`CLAUDE.local.md` now carries the rule against `Co-Authored-By` trailers.** It is still untracked and listed in `.git/info/exclude`; `.gitignore` was not edited.

### 10. Verification

- `python -m pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log`: 484 passed, 2 skipped (both need Halo importable).
- `python scripts/edgethink/gate12_probe.py check-env` on the workstation: 13 pass, 1 fail (`whitehalo_1_3_0`, not installed here), 1 skip, as before.
- No Modal container and no Hugging Face job is running, checked after the last job.
- `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore`, `competition/submission.yaml` and `base_commit` are unchanged; `final_review` is false; `quantization/ste.py` and `export_w3_ptq.py` are unchanged; `precision_grid`, `paths` and `gate5_rollout_floor` in the manifest are asserted equal before and after the edit; nothing was pushed to `public`.

### 11. For the research lead

1. **Genuine uniform `W3` cannot be reached by snapping.** The best zero-shot uniform `W3` is 45.8% on MMLU-Pro with 1.3% on dev_math (`g=32`, clipped). Distillation is needed for math at three bits, and Run C shows what it has reached so far on the active grid: 46.7% and 33.3%.
2. **Clipped scales are the cheapest improvement found** (no bytes, +20.8 points on MMLU-Pro at `g=64`), but the trainer cannot hold them. Using them in training is a quantizer change (section 6).
3. **For a mostly-`W3` grid, the fourth bit belongs on the attention projections and `down_proj`.** That grid without training equals Run C with it, at 3.684 bpw. `W4` on the MLP costs twice the bytes for less.
4. **The safety net is complete:** `stock_w4_ptq_g64` meets all four floor bars at 4.250 bpw with no training.
5. **The size at stake is smaller than the bits suggest.** With 7.0 GB of BF16 embeddings in every variant, `W4 g=64` is 5.0% larger than `W3 g=64` as a whole packed model, and Google's own `W4` checkpoint is the same size as ours would be.
6. **Open decisions, all yours, with the precision lock on 6 December:** whether the flagship stays uniform `W3 g=64`, moves to `W4` on attention and `down_proj`, or falls back to `W4 g=64`; whether to distill from stock on the chosen grid; and whether stored clipped scales are worth a quantizer change. I changed no grid, no floor and no path.

## Run C precision diagnostics: three models on the same prefixes, matched single-token forks, and one more stock snap

- **Timestamp:** 2026-12-04, 00:38Z to 01:01Z for the five jobs; this entry written 01:20Z.
- **Commits:** `e2ae0305` (a calibration per module kind in the diagnostic snap, the `stock_w4_attn_down_mse` variant), `f412e091` (the scorer, the report, the forks, the job runner), both pushed to `origin/work` before the first job; this entry and the manifest in the commit after them.
- **What this is and is not:** diagnostics without training. The active grid stays `W3 g=64` with absmax scales on all 258 decoder linears. `quantization/ste.py`, `export_w3_ptq.py`, `precision_grid`, `paths`, `gate5_rollout_floor`, `halo/`, `submission.yaml` and `final_review: false` are unchanged. MATH-500 was not read, nothing went to `public`, no Modal job ran. No checkpoint outlived its job, and no branch of section 3 is training data.
- **Files added:** `scripts/edgethink/three_way_scorer.py`, `three_way_report.py`, `counterfactual_forks.py`, `hf_jobs_pcd_diagnostics.py`, with `tests/edgethink/test_three_way_scorer.py`, `test_three_way_report.py`, `test_counterfactual_forks.py`, `test_hf_jobs_pcd_diagnostics.py`.
- **Files changed:** `quantization/mixed_precision.py`, `scripts/edgethink/snap_by_kind.py`, `hf_jobs_snap_sweep.py`, `snap_sweep_report.py`, `configs/edgethink/snap_sweep.json`, `configs/edgethink/precision_manifest.json` (`exploratory_diagnostics.pcd_diagnostics` only), and the tests of those.

### 1. The scorer and what it checks before it scores

`three_way_scorer.py` reads the same token prefixes under three sets of weights: the stock teacher `pT` (`google/gemma-4-E4B-it@4ecc2ba6`), Run C's BF16 master weights `pM` (`checkpoints/runC_master_bf16` of the bucket) and those weights snapped to the active grid `pQ`. One model is on the GPU at a time. It leaves the hidden state before every scored position, and the three distributions then come from the training objective's output path: the model's own LM head, the soft cap of 30 in BF16, and a float32 `log_softmax` over all 262,144 tokens, 256 positions at a time. No top-k cut enters a divergence. Everything is in nats.

- **The student is the snap, checked in every job:** all 258 decoder linears of the served checkpoint equal `quantization.ste.snap_weight(master, 3, 64).snapped_weight` bit for bit, and the other 1,818 tensors equal the master's. The SHA-256 of the 258 tensors is `37661a72952732e1...` in all four jobs. A test pins the same check against `snap_checkpoint_by_kind` and against `STEQuantizedLinear.snap_to_grid()`, which is what `export_w3_ptq.py` calls.
- **The output path is the model's own:** on 512 tokens, the head and soft cap applied to the backbone's hidden states differ from each model's own `logits` by a mean of 0.0 (uncapped: 0.14 to 0.37). The scorer now refuses a model whose own logits are uncapped.
- **The scorer's `pQ` is what the server sampled from:** 398,082 of 398,082 archived Run C tokens (Set B) and 261,696 of 261,696 tokens of section 3 sit inside the student's 64 most likely tokens (largest rank 48 in section 3). vLLM samples with top-k 64, so a token outside it would mean the two engines disagree.
- **Memory and time:** the 1-row check (the longest row, 8,822 tokens) peaked at 20.6 GB of the 96 GB; the full run at 28.1 GB. 528,680 positions took 250 s of scoring inside a 328 s job. Nothing had to fall back.
- **Unit tests (CPU):** hand arithmetic for KL, JS, entropy and ranks; ties to the lowest token id for the argmax and for the top-K set; the top-K mass not renormalized; chunked statistics equal to unchunked ones on the same BF16 logits to 1e-6; a scored position reads the hidden state of the token before it.

### 2. Task 1: `s = JS(pM, pQ)` against ordinary teacher-student disagreement

`d = KL(pT || pM)`, `s = JS(pM, pQ)`, `e = max(0, KL(pT || pQ) - d)`, `u_K` = the teacher's true probability on the student's `K` most likely tokens.

- **Set A, teacher-generated:** 120 rows of `mix_75_25_v4`, 30 per category, rendered and masked as the trainer read them. 130,598 scored tokens (math 74,936, IFEval-style 16,925, general QA 31,008, tool calling 7,729).
- **Set B, generated by the `W3` student:** 96 archived Run C completions: all 56 MMLU-Pro STEM items (21 passed, 35 failed) and 20 passed and 20 failed `dev_math` items drawn with a fixed seed. 398,082 scored tokens.
- The sets are never pooled. Command: `python scripts/edgethink/three_way_report.py report --rows artifacts/pcd_diagnostics/three_way_rows.jsonl --positions artifacts/pcd_diagnostics/three_way/positions.pt --scorer-report artifacts/pcd_diagnostics/three_way/scorer_report.json --out artifacts/pcd_diagnostics/runC_three_way_report.json`.

| | mean | p50 | p75 | p90 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|
| Set A `d` | 0.1031 | 0.0019 | 0.0935 | 0.3282 | 0.5304 | 1.1072 |
| Set A `s` | 0.0314 | 0.0014 | 0.0363 | 0.1089 | 0.1601 | 0.2696 |
| Set A `e` | 0.0521 | 0.0000 | 0.0121 | 0.1483 | 0.3072 | 0.7883 |
| Set A `KL(pT||pQ)` | 0.1173 | 0.0042 | 0.1118 | 0.3759 | 0.5990 | 1.2008 |
| Set A `H(pT)` | 0.3996 | 0.0096 | 0.5909 | 1.4025 | 1.9586 | 2.9161 |
| Set B `d` | 0.0846 | 0.0015 | 0.0669 | 0.2429 | 0.4134 | 1.0311 |
| Set B `s` | 0.0282 | 0.0013 | 0.0294 | 0.0912 | 0.1419 | 0.2869 |
| Set B `e` | 0.0848 | 0.0001 | 0.0240 | 0.2115 | 0.4472 | 1.4007 |
| Set B `KL(pT||pQ)` | 0.1446 | 0.0044 | 0.1131 | 0.4006 | 0.7014 | 1.8717 |
| Set B `H(pT)` | 0.3717 | 0.0095 | 0.5329 | 1.3022 | 1.8521 | 2.8152 |

`u_16` is 1.0000 at the median in both sets (mean 0.988 and 0.991, p10 0.982 and 0.987); `u_32` mean 0.994 and 0.996. By domain in Set A, `s` is largest on general QA (mean 0.061) and IFEval-style rows (0.056) and smallest on math (0.016) and tool calling (0.011). Every group's p10 to p99, standard deviation, `JS(pT, pQ)` and the master's mass on the top 16 and 32 are in the report file.

**Is `s` non-degenerate?** Yes. It is above 0.001 nats at 52% of Set A's positions and 51% of Set B's, above 0.01 at 38% and 36%, above 0.1 at 11% and 9%. Master and student prefer different tokens at 10.8% and 10.0% of positions.

**Is `s` distinct from ordinary teacher-student disagreement?** Mostly not, by rank. Pearson / Spearman of `s`, all positions of each set:

| `s` against | Set A | Set B |
|---|---:|---:|
| `KL(pT || pQ)` | 0.694 / 0.957 | 0.649 / 0.955 |
| `JS(pT, pQ)` | 0.756 / 0.957 | 0.755 / 0.956 |
| `d = KL(pT || pM)` | 0.665 / 0.930 | 0.420 / 0.908 |
| `e` | 0.528 / 0.295 | 0.636 / 0.442 |
| `H(pT)` | 0.700 / 0.922 | 0.537 / 0.904 |
| `u_16` | -0.486 / -0.842 | -0.359 / -0.811 |
| `u_32` | -0.422 / -0.824 | -0.308 / -0.795 |
| token position | -0.128 / -0.121 | -0.018 / 0.020 |

- **Rank order is shared.** A Spearman of 0.96 with `KL(pT || pQ)` and 0.90 to 0.92 with the teacher's entropy says the positions where the snap moves the distribution are the positions where the teacher is uncertain, and those are also where the master already differs from the teacher. 81% of the top quartile of `s` is in the top quartile of `KL(pT || pQ)` (both sets) and 79% and 74% in the top quartile of `d`.
- **Magnitude is less shared.** Pearson is 0.65 to 0.69 with `KL(pT || pQ)`, and with `d` it falls from 0.67 on teacher text to 0.42 on the student's own text. `s` carries information beyond rank mainly in how large it is at the uncertain positions.
- **The excess `e` is the least redundant with `s`** (Spearman 0.30 and 0.44). It is 44% of the summed `KL(pT || pQ)` on Set A and 59% on Set B: on its own trajectories more of the student's distance from the teacher is not already in the master.
- **Position does not matter.**

**2x2 of `s` against `u_16`.** Cutoffs were fixed in `three_way_report.STRATA` before any job: primary = `s` at or above the set's p75, `u_16` below the set's median; sensitivity = `s` at or above the median, `u_16` below p25.

| Set, cut | Cell | Share | Mean `KL(pT||pQ)` | Mean `d` | Mean `s` | Argmax M != Q |
|---|---|---:|---:|---:|---:|---:|
| A, primary | high `s`, low `u_16` | 23.8% | 0.3995 | 0.3478 | 0.1134 | 40.0% |
| A, primary | high `s`, high `u_16` | 1.2% | 0.2284 | 0.2271 | 0.0935 | 31.5% |
| A, primary | low `s`, low `u_16` | 26.1% | 0.0640 | 0.0583 | 0.0107 | 3.0% |
| A, primary | low `s`, high `u_16` | 48.9% | 0.0060 | 0.0050 | 0.0011 | 0.2% |
| B, primary | high `s`, low `u_16` | 23.1% | 0.4762 | 0.2604 | 0.1010 | 37.3% |
| B, primary | high `s`, high `u_16` | 1.9% | 0.4726 | 0.2124 | 0.1112 | 34.1% |
| B, primary | low `s`, low `u_16` | 26.9% | 0.0797 | 0.0640 | 0.0083 | 2.3% |
| B, primary | low `s`, high `u_16` | 48.1% | 0.0087 | 0.0067 | 0.0010 | 0.2% |
| A, sensitivity | high `s`, low `u_16` | 24.9% | 0.3595 | 0.3037 | 0.0923 | 31.8% |
| A, sensitivity | high `s`, high `u_16` | 25.1% | 0.1073 | 0.1064 | 0.0335 | 11.4% |
| A, sensitivity | low `s`, low `u_16` | 0.1% | 0.0381 | 0.0366 | 0.0008 | 0.0% |
| A, sensitivity | low `s`, high `u_16` | 49.9% | 0.0018 | 0.0016 | 0.0001 | 0.0% |
| B, sensitivity | high `s`, low `u_16` | 24.7% | 0.3787 | 0.2249 | 0.0746 | 27.7% |
| B, sensitivity | high `s`, high `u_16` | 25.3% | 0.1936 | 0.1076 | 0.0381 | 12.4% |
| B, sensitivity | low `s`, low `u_16` | 0.3% | 0.1211 | 0.1037 | 0.0007 | 0.0% |
| B, sensitivity | low `s`, high `u_16` | 49.7% | 0.0034 | 0.0031 | 0.0001 | 0.0% |

- **The primary `u_16` cutoff saturates.** The median of `u_16` is 0.999998, so "low" means any teacher mass at all outside the student's top 16. The sensitivity cut (p25, 0.9996) is the more informative one.
- **`s` and low support overlap go together:** almost no position has low `s` and low `u_16` under the sensitivity cut (0.1% and 0.3%). At high `s`, losing support roughly doubles to triples `KL(pT || pQ)` (0.36 against 0.11 on A, 0.38 against 0.19 on B).
- **Top-16 support covers nearly all of the teacher:** the mean teacher mass outside the student's top 16 is 1.2% (A) and 0.9% (B), outside the top 32 0.6% and 0.5%.

**Set B, failed against passed traces** (per-trace means, failed minus passed, 10,000 bootstrap draws over traces):

| | `dev_math` (20 / 20) | MMLU-Pro STEM (21 / 35) |
|---|---:|---:|
| mean `s` | +0.0066 [+0.0029, +0.0101] | -0.0004 [-0.0065, +0.0051] |
| mean `d` | +0.0182 [+0.0062, +0.0300] | +0.0024 [-0.0132, +0.0169] |
| mean `e` | +0.0154 [+0.0058, +0.0244] | -0.0033 [-0.0233, +0.0148] |
| mean `KL(pT || pQ)` | +0.0295 [+0.0113, +0.0467] | -0.0014 [-0.0343, +0.0288] |
| argmax M != Q | +2.5 points [+1.0, +3.9] | +0.4 points [-1.7, +2.2] |
| share high `s`, low `u_16` | +7.6 points [+3.6, +11.4] | +1.5 points [-3.6, +6.2] |
| scored tokens per trace | +2,995 [+1,642, +4,278] | +2,047 [+1,000, +3,088] |

- **On `dev_math` failed traces carry more of everything:** more `s`, more `d`, more `e`, more argmax flips. Each is about a third higher than in passed traces. `s` does not separate itself from `d` here: both rise together.
- **On the STEM items nothing differs** between passed and failed traces except length.
- **The pooled "all" scope of the report mixes the two suites** and should not be read; the table above is per suite. Failed traces are twice as long in both suites, and the association is observational.

### 3. Task 2: matched single-token forks (60 training-domain math problems)

**Defined in `counterfactual_forks.py` and committed (`f412e091`) before the baseline job; the selection reads no grade and takes no gold answer.**

- **Problems:** 60 drawn with seed 20261205 from the 2,339 of 2,500 DeepScaleR `train_math` requests whose gold answer the frozen grader's symbolic stage parses. None is in `dev_math`; MATH-500 was not read.
- **Baseline (job `baseline`):** one trajectory per problem from the student, frozen sampling (temperature 1.0, top-p 0.95, top-k 64), 8,192 tokens, one seed per problem, the prompt sent as token ids. 261,696 tokens; 20 of 60 correct (33.3%; relaxed 38.3%), 14 truncated, 19 without a boxed answer.
- **Eligible fork:** a sampled position `t` with `argmax(pM) != argmax(pQ)` (ties to the lowest id), `16 <= t < C - 32`, before the token that opens the last boxed answer, and the master's token neither the sampled one nor a stop token.
- **Bins over all eligible forks:** high-`s` = at or above p75 (0.1936), lower-`s` = at or below the median (0.1205).
- **Pairing:** per problem, one high-`s` fork drawn with the problem's own seed, and the problem's lower-`s` fork nearest to it in `H(pM)`, relative position, `log pM(alt)` and `log pQ(alt)`, each scaled by its standard deviation.
- **Branches (job `branches`):** from the same prefix, `orig_w3` forces the sampled token and `master_alt` forces `argmax(pM)`; both continue under the same snapped student with one seed per fork and `8192 - (t + 1)` tokens left. 240 continuations, 603,340 tokens, none failed, no prompt-length mismatch.

| | Count |
|---|---:|
| scored positions | 261,696 |
| master and student prefer different tokens | 23,975 (9.2%) |
| removed: in the first 16 tokens | 50 |
| removed: in the last 32 tokens | 106 |
| removed: at or after the last boxed answer | 0 (they are all in the last 32) |
| removed: the master prefers the sampled token | 5,211 |
| removed: the master prefers a stop token | 0 |
| eligible | 18,608 (high-`s` 4,652, lower-`s` 9,304, between 4,652) |
| problems with a matched pair | 60 of 60 (median 246 eligible forks each) |

**Matching quality** (60 pairs; difference in units of the feature's standard deviation over all eligible forks):

| | high-`s` | lower-`s` | standardized difference |
|---|---:|---:|---:|
| `s` | 0.280 | 0.099 | |
| `H(pM)` | 0.998 | 1.085 | -0.12 |
| relative position | 0.476 | 0.484 | -0.03 |
| `log pM(alt)` | -0.487 | -0.653 | +0.38 |
| `log pQ(alt)` | -2.834 | -1.896 | -0.85 |

Entropy and position are matched. `pQ(alt)` cannot be: a high `s` at a fork is the student giving the master's token little mass. The sampled token was the student's own most likely token at 45 high-`s` and 43 lower-`s` forks.

**Paired outcomes, frozen grader (strict boxed), 60 problems, one pair per arm; 95% intervals from 10,000 draws that resample problems:**

| | high-`s` | matched lower-`s` | high minus lower |
|---|---:|---:|---:|
| `orig_w3` correct | 30.0% (18) | 30.0% (18) | 0.0 [-10.0, +8.3] |
| `master_alt` correct | 28.3% (17) | 30.0% (18) | -1.7 [-10.0, +6.7] |
| net accuracy change | -1.7 [-10.0, +5.0] | 0.0 [-10.0, +10.0] | -1.7 [-16.7, +11.7] |
| rescues (wrong to right), share of pairs | 3.3% (2) [0.0, 8.3] | 8.3% (5) [1.7, 15.0] | -5.0 [-13.3, +3.3] |
| harms (right to wrong), share of pairs | 5.0% (3) [0.0, 11.7] | 8.3% (5) [1.7, 16.7] | -3.3 [-13.3, +5.0] |
| rescue rate among the wrong | 4.8% of 42 [0.0, 12.2] | 11.9% of 42 [2.6, 22.5] | -7.1 [-19.1, +4.4] |
| harm rate among the right | 16.7% of 18 [0.0, 35.3] | 27.8% of 18 [7.7, 50.0] | -11.1 [-38.4, +15.3] |
| mean total tokens, `orig_w3` | 4,351 | 4,623 | |
| mean total tokens, `master_alt` | 4,610 | 4,494 | |
| change in total tokens | +259 [-20, +596] | -128 [-344, +94] | +387 [+2, +828] |
| truncated, `orig_w3` | 20.0% | 21.7% | -1.7 [-10.0, +6.7] |
| truncated, `master_alt` | 25.0% | 18.3% | +6.7 [+1.7, +13.3] |

- **No rescue effect.** Replacing the student's token with the master's at a high-`s` fork rescued 2 answers and harmed 3. At the matched lower-`s` forks it rescued 5 and harmed 5. Every interval on accuracy covers zero, and the point estimates do not favour high `s`.
- **The noise floor is the lower-`s` arm and the baseline.** Both branches are fresh samples at temperature 1.0: `orig_w3` reproduces the baseline's grade in 52 (high) and 54 (lower) of 60 pairs, so about 12% of grades flip from resampling the same prefix with the same token. Rescues and harms at 3% to 8% are inside that.
- **One difference clears zero and it points the wrong way:** forcing the master's token at a high-`s` fork lengthens the trajectory (+259 tokens against -128 at lower-`s`, difference +387 [+2, +828]) and truncates more (+6.7 points [+1.7, +13.3]). With twelve rows in the table and no correction, treat it as a lead, not a finding.
- **The relaxed reading (informational) agrees:** net change -3.3 [-11.7, +5.0] at high `s`, -1.7 [-11.7, +8.3] at lower `s`.
- **Power:** with 60 pairs the half-width on a net change is 8 to 10 points. An effect smaller than that is not excluded.
- **Verdict by the standing rule: inconclusive for a small effect, no support for a large one.** A single high-`s` token is not what decides a `dev_math`-style answer under this student.

Commands: `python scripts/edgethink/counterfactual_forks.py requests --out artifacts/pcd_diagnostics/counterfactual/requests.jsonl`; `... select --requests <dir>/requests.jsonl --completions <dir>/baseline/completions.jsonl --positions <dir>/baseline/positions.pt --out-dir <dir>`; `... report --requests <dir>/requests.jsonl --completions <dir>/baseline/completions.jsonl --forks <dir>/forks.json --branches <dir>/branches/completions.jsonl --out <dir>/report.json`. Every graded text is the decoded prefix, forced token and continuation together; the decoded baseline equals the server's text for all 60.

### 4. Task 3: `stock_w4_attn_down_mse` (3.684 bpw)

`W4` with absmax scales on the attention projections and `down_proj` (174 layers), `W3` with a clipped scale per group (`f` in 0.60 to 1.00) on `gate_proj` and `up_proj` (84 layers), group size 64, snapped from the stock model. The calibration is selective, and `snap_report.json` lists it for each of the seven kinds. The search cut squared error on the two `W3` kinds by 33.4% (mean factor 0.751). It weighs what `stock_w4_attn_down` weighs: +211.0 MB packed over the active grid. Same 390 prompts, same frozen scorers.

| | bf16 | Run C `W3 g=64` | `stock_w3_mse_g64` | `stock_w4_attn_down` | **`stock_w4_attn_down_mse`** | `stock_w4_ptq_g64` |
|---|---:|---:|---:|---:|---:|---:|
| bits per weight, decoder linears | 16.000 | 3.250 | 3.250 | 3.684 | **3.684** | 4.250 |
| MMLU-Pro non-math | 66.2% | 46.7% | 32.9% | 49.2% | **58.3%** | 63.3% |
| engineering / chemistry / physics | 14 / 13 / 13 | 6 / 7 / 8 | 8 / 4 / 6 | 7 / 6 / 10 | **8 / 11 / 12** | 8 / 13 / 15 |
| dev_math, frozen scorer | 52.7% | 33.3% | 8.7% | 32.0% | **21.3%** | 43.3% |
| dev_math valid format | 82.0% | 71.3% | 30.0% | 55.3% | **44.7%** | 67.3% |
| dev_math relaxed (informational) | 59.3% | 36.7% | 11.3% | 46.7% | **49.3%** | 59.3% |
| dev_math truncated | 4.7% | 15.3% | 33.3% | 13.3% | **11.3%** | 4.7% |
| dev_math mean tokens | 3,417 | 4,413 | 5,812 | 4,353 | **3,793** | 3,526 |
| dev_math A(1024) / A(2048) | 5.3 / 20.0 | 6.7 / 13.3 | 1.3 / 5.3 | 4.0 / 13.3 | **4.7 / 10.0** | 4.0 / 14.7 |

Paired differences of `stock_w4_attn_down_mse`, 10,000 draws:

| against | MMLU-Pro non-math | dev_math |
|---|---:|---:|
| `stock_w4_attn_down` | +9.2 [+2.9, +15.4] | -10.7 [-18.0, -3.3] |
| `stock_w4_ptq_g64` | -5.0 [-11.3, +0.8] | -22.0 [-30.7, -13.3] |
| Run C `W3 g=64` | +11.7 [+5.0, +18.3] | -12.0 [-20.7, -3.3] |
| bf16 | -7.9 [-13.8, -2.5] | -31.3 [-40.0, -22.7] |

- **Clipping the two `W3` kinds buys MMLU-Pro and costs boxed answers.** +9.2 points on MMLU-Pro over the same grid with absmax scales, within 5 points of the full `W4` snap. On `dev_math` the frozen scorer falls 10.7 points.
- **The `dev_math` loss is format, not arithmetic.** Valid format drops from 55.3% to 44.7%, and the relaxed reading is 49.3% against 46.7%. The model reaches the answer about as often and boxes it less often. The frozen scorer is the one that counts.
- **Truncation and length improve** (11.3% truncated, 3,793 mean tokens).
- One seed, 150 and 240 prompts.

### 5. Compute and credit

| Job | Hardware | Running seconds | Cost |
|---|---|---:|---:|
| `three_way`, 1-row check | Hugging Face Jobs, 1 x `rtx-pro-6000` | 132 | $0.10 |
| `three_way`, 216 rows | Hugging Face Jobs, 1 x `rtx-pro-6000` | 328 | $0.25 |
| `baseline`, 60 problems and scoring | Hugging Face Jobs, 1 x `rtx-pro-6000` | 502 | $0.38 |
| `branches`, 240 continuations | Hugging Face Jobs, 1 x `rtx-pro-6000` | 416 | $0.32 |
| `stock_attn_down_mse`, one variant | Hugging Face Jobs, 1 x `rtx-pro-6000` | 473 | $0.36 |
| **Total** | | **1,851 GPU seconds (0.51 GPU-hours)** | **$1.41** |

- **Against the plan of $3.30 to $5.60:** $1.41. Task 1 $0.35, Task 2 $0.70, Task 3 $0.36. Each job ran under ten minutes.
- **Modal: $0 this round.** `modal billing report --start 2026-12-01 --end 2026-12-05 --resolution d --json`, read at 01:03Z: $67.28, the same as before ($12.67 on 2 December, $54.62 on 3 December, nothing on 4 December). About **$132.72 of the $200 of credit** is left.
- **Hugging Face Jobs, all sixteen jobs of the account:** 8,713 seconds on `rtx-pro-6000` at $2.75/h, **$6.66**, in twelve jobs, plus the four H200 jobs of Gate 2 (1,272 s, $1.77), $8.43 in all.
- **Balance:** the API exposes no balance, so the remainder is arithmetic: about **$143.34 of the 150 credits** if the H200 jobs went to the first $10, about $141.57 if they did not. The billing page is authoritative.
- **No multi-GB transfer through the workstation:** the largest file fetched is the 55 MB of positions. The stock model came from the Hub inside each job and the master weights from the bucket.
- **Nothing is running:** `hf jobs ps` and `modal container list` are both empty (read at 01:02Z).

### 6. Deviations and loose ends

- **Set A is 130,598 scored tokens, below the 150,000 to 250,000 asked for.** 30 rows per category was the pre-set count and tool-calling rows are short. I did not enlarge it after the fact.
- **Set A's mask is the assistant's tokens through `<turn|>`, without the `<|turn>model` header.** Halo's own labels include the header, one token more on some rows.
- **The 1-row VRAM check was a job of its own** ($0.10), on the longest row.
- **Task 2 ran as two jobs with the selection on the workstation between them,** not one job. The selection code was committed before the baseline job and has no access to a gold answer; a test runs it twice with different answers and compares the files.
- **"Verifiable gold" is defined as: the frozen grader equates the answer with itself in brackets,** which succeeds only when the symbolic stage parses it. 161 of 2,500 pool answers fail it (ratios, intervals, tuples, percentages).
- **Lower-`s` is at or below the median of eligible forks,** which are already positions where master and student disagree. It is a lower-`s` control, not a zero-`s` one: its median `s` is 0.103.
- **Branch A is a fresh sample, not the baseline replayed.** The baseline's own grade is reported beside it.
- **Review before the paid jobs** (an independent agent, no blocker). Fixed before submitting: the scorer refuses a model whose own logits are uncapped; a fork can no longer be its own control when the two cutoffs meet; the runner refuses to submit when `HEAD` lacks a script the job runs; the baseline sends token ids so that the scorer's prefix is the server's.
- **`three_way_report.py` printed two non-ASCII characters** that a cp1252 console refuses; they are ASCII now. The numbers were already on disk.
- **Per-suite, not pooled:** the report's "all" scope for passed against failed mixes `dev_math` and STEM traces.
- **No multiplicity correction** on the tables of sections 2 and 3. They are descriptive diagnostics, not pre-registered hypothesis tests.
- **The Modal secret `edgethink-hf-token` is kept,** as instructed, and was not used.

### 7. Verification

- `python -m pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log`: 558 passed, 2 skipped (both need Halo importable).
- `python scripts/edgethink/gate12_probe.py check-env` on the workstation: 13 pass, 1 fail (`whitehalo_1_3_0`, not installed here), 1 skip, as before.
- All five jobs ended `COMPLETED` with a passing summary; none was retried.
- `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore`, `competition/submission.yaml` and `base_commit` are unchanged; `final_review` is false; `quantization/ste.py` and `export_w3_ptq.py` are unchanged; `precision_grid`, `paths` and `gate5_rollout_floor` are asserted equal before and after the manifest edit; nothing was pushed to `public`; no commit carries a `Co-Authored-By` trailer.

### 8. For the research lead

1. **`s` is real but not a new axis.** It is non-zero at half of all positions and it ranks positions almost exactly as `KL(pT || pQ)` and the teacher's entropy do (Spearman 0.96 and 0.90 to 0.92). A loss weighted by `s` would mostly re-weight towards the positions where the teacher is uncertain. What `s` adds over that is magnitude, and the less redundant quantity is the excess `e` (Spearman 0.30 to 0.44 with `s`).
2. **On the student's own text most of its distance from the teacher is excess over the master** (59% of `KL(pT || pQ)` on Set B against 44% on teacher text). That is the exposure gap a QAD or PCD objective on student rollouts would be aimed at.
3. **Support overlap is high.** The teacher puts 99% of its mass on the student's top 16. A top-16 or top-32 target loses under 1% of teacher mass on average, with a tail (p10 of `u_16` is 0.98).
4. **Failed `dev_math` traces carry more `s`, `d` and `e`, all together; failed STEM traces do not.** Observational, and failed traces are twice as long.
5. **A single high-`s` token does not decide the answer.** Swapping in the master's token rescued 2 and harmed 3 of 60, against 5 and 5 at matched lower-`s` forks. Whatever precision-sensitivity costs on math is spread over many tokens, or is not token-local at all.
6. **Clipped `W3` scales on the MLP input projections are worth 9 points of MMLU-Pro at 3.684 bpw and cost 11 points of boxed `dev_math`,** with the relaxed reading flat. If that grid is considered, the open question is answer format, which training or the output contract would have to fix.
7. **Open decisions, all yours:** whether the eight-point report and Modal QAD or PCD spend go ahead, and on which grid. I changed no grid, no floor and no path.

## Activation-weighted `W3` clipping on the stock model, QUASAR's `W4A16 g=64` as an external baseline, and an audit of the math corpus

- **Timestamp:** 2026-12-04, 02:54Z to 03:22Z for the three jobs; this entry written 03:50Z.
- **Commits:** `815e7ac1` (the `act` calibration, the moments, the rows, the probe, the job runner, both audits), committed before the first job and pushed with this entry; this entry, the manifest, the report script and the `--sweep-dir` fix in the commit after it.
- **What this is and is not:** diagnostics without training. The active grid stays `W3 g=64` with absmax scales on all 258 decoder linears. `quantization/ste.py`, `export_w3_ptq.py`, `precision_grid`, `paths`, `gate5_rollout_floor`, `halo/`, `submission.yaml` and `final_review: false` are unchanged. MATH-500 was not read, nothing went to `public`, no Modal job ran. No snapped checkpoint outlived its job.
- **Files added:** `scripts/edgethink/activation_moments.py`, `calibration_rows.py`, `teacher_kl_probe.py`, `hf_jobs_act_calibration.py`, `act_calibration_report.py`, `mix_design_audit.py`, with `tests/edgethink/test_activation_calibration.py`, `test_hf_jobs_act_calibration.py`, `test_act_calibration_report.py`, `test_mix_design_audit.py`.
- **Files changed:** `quantization/mixed_precision.py`, `scripts/edgethink/snap_by_kind.py`, `hf_jobs_snap_sweep.py`, `precision_audit.py`, `configs/edgethink/snap_sweep.json`, `configs/edgethink/precision_manifest.json` (`exploratory_diagnostics.act_calibration` and `updated_utc` only), and the tests of those.

### 1. The `act` calibration and its checks (no GPU)

`mse` picks, for each group of a row, the clipping factor `f` of `0.60, 0.65, ..., 1.00` with the lowest `sum_i (w_i - Q_f(w_i))^2`. `act` runs the same search on `sum_i a_i (w_i - Q_f(w_i))^2`, where `a_i = E[x_i^2]` is the mean squared input of channel `i`. Everything else is `mse`'s: the nine factors, the seven levels `-3..3` (fifteen at `W4`), the scale stored in BF16 and clamped at the quantizer's floor, the larger factor on a tie.

- **A group's weights are divided by its largest before the comparison.** That does not move the argmin. It keeps float32 sums in range, and it makes weights that are equal inside every group give the bytes of `mse`.
- **A group whose channels all have `a_i = 0` is searched unweighted.** No such group exists on the stock model: no channel of any of the 258 layers is silent on the calibration rows.
- **`a_i` is a diagonal proxy.** `sum_i a_i (w_i - q_i)^2` equals `E||(W - Q) x||^2` only if input channels are uncorrelated. No cross term is collected.
- **Every snap reports two errors now, whatever its calibration:** `||W - Q||^2 / ||W||^2`, and the same with every channel weighted by `a_i`. Each is given as the ratio of sums over layers and as the mean of the layers' ratios.
- **Clipping factors are saved as one `uint8` index per group.** The index is read off the stored scale, and the file is written only if the snap from those indices, without a search, equals the searched snap byte for byte on every layer. The file's bytes are deterministic (one metadata key).
- **Unit tests (CPU):** equal weights reproduce `mse` byte for byte (codes, scales, snapped values) at `W3` and `W4`, group sizes 32 and 64; the weighted search agrees with a float64 reference of the objective; one heavily weighted channel decides its group's factor; a dead group falls back to the unweighted choice and a dead channel changes nothing; every scale is a BF16 value on the factor grid and every code is in range; weights of a wrong shape, negative or not finite are refused.

### 2. Calibration rows, probe rows and moments

`calibration_rows.py`, seed 20261207. Both sets are rendered with the pinned training template and masked as the trainer masks them.

| Set | From | Rows | Rendered tokens | Supervised tokens | math / QA / IFEval / tools |
|---|---|---:|---:|---:|---|
| Calibration | `mix_75_25_v4/mix.jsonl` | 172 | 219,878 | 194,949 | 40 / 37 / 51 / 44 rows; 55.0 / 22.0 / 13.0 / 10.0% of tokens |
| Probe | `mix_75_25_v4/heldout.jsonl` (137 rows) | 32 | 55,463 | 52,021 | 18 / 7 / 4 / 3 rows |

- **Training-only:** 0 calibration rows are in the held-out split, 0 open with a user message found inside any of the 710 rendered evaluation prompts (15 opening messages are under 50 characters and were not looked for), 0 probe rows are training rows. MATH-500 is not among the files read.
- **Shares are of rendered tokens, not rows.** A row is taken whole, shuffled by the seed, unless it would pass its category's share. Repeated copies (`#n`) and rows over 8,192 tokens are not eligible.
- **Moments:** forward pre-hooks on the 258 decoder linears of `google/gemma-4-E4B-it@4ecc2ba6` in BF16 under `torch.no_grad()`, one row at a time, no padding. The hooks saw 219,878 positions on every layer, the rows' token count. 34 s of forward, peak 17.7 GB. `activation_moments.safetensors` is 3.9 MB, SHA-256 `976045f44a68d834...`, the same bytes in both jobs.
- **How uneven the channels are** (mean over groups of `(sum a)^2 / (n sum a^2)`, 1 when a group's channels weigh the same): `gate_proj` and `up_proj` 0.78 at group size 32 and 0.73 at 64; `o_proj` 0.75 and 0.69; `k_proj` and `v_proj` 0.49 and 0.41; `q_proj` 0.44 and 0.34; `down_proj` 0.41 and 0.33. The weighting has the most to say on `q_proj` and `down_proj`.

### 3. Task 1 results: `act` against `mse` and absmax (`act_full`, 390 prompts)

One job snapped six variants of the stock model with the moments, scored all six against the BF16 teacher on the probe rows, and served the two `act` variants. The scores of the four others are those of the earlier jobs; today's snaps of the two `mse` variants report the same mean factor and the same error reduction to every printed digit. Probe KL is `KL(pT || pQ)` in nats at 52,021 assistant tokens, exact over the 262,144 tokens of the vocabulary. The teacher scored against itself is at 0.0 nats in every pass.

| | `stock_w3_ptq_g32` | `stock_w3_mse_g32` | **`stock_w3_act_g32`** | `stock_w4_attn_down` | `stock_w4_attn_down_mse` | **`stock_w4_attn_down_act`** | `stock_w4_ptq_g64` | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bits per weight, decoder linears | 3.500 | 3.500 | **3.500** | 3.684 | 3.684 | **3.684** | 4.250 | 16.000 |
| `W3` layers and their calibration | 258, absmax | 258, `mse` | **258, `act`** | 84, absmax | 84, `mse` | **84, `act`** | 0 | |
| weight error, of sums | 5.646% | 4.212% | **4.462%** | 5.180% | 3.602% | **3.683%** | | |
| activation-weighted error, of sums | 8.071% | 6.278% | **4.023%** | 2.701% | 2.422% | **2.370%** | | |
| activation-weighted error, mean over layers | 6.578% | 4.969% | **3.904%** | 3.645% | 2.776% | **2.667%** | | |
| activation-weighted error, `gate_proj` / `up_proj` | 6.71 / 6.72% | 4.84 / 4.92% | **4.09 / 4.36%** | 8.59 / 8.43% | 5.45 / 5.49% | **4.81 / 5.02%** | | |
| mean clipping factor | | 0.823 | **0.800** | | 0.751 | **0.740** | | |
| probe KL, mean over tokens (nats) | 0.3577 | 0.2677 | **0.2157** | 0.1621 | 0.1214 | **0.1147** | | |
| probe KL, mean over rows (nats) | 0.4591 | 0.3398 | **0.2878** | 0.2126 | 0.1680 | **0.1537** | | |
| probe KL, math / QA / IFEval / tools | .276 / .811 / .677 / .227 | .193 / .678 / .569 / .166 | **.147 / .597 / .471 / .140** | .116 / .421 / .311 / .127 | .081 / .348 / .248 / .073 | **.076 / .331 / .241 / .066** | | |
| probe top token is the teacher's | 84.9% | 87.1% | **88.2%** | 90.1% | 91.4% | **91.5%** | | |
| MMLU-Pro non-math | 20.4% | 45.8% | **50.8%** | 49.2% | 58.3% | **55.4%** | 63.3% | 66.2% |
| engineering / chemistry / physics | 2 / 3 / 0 | 5 / 7 / 5 | **8 / 6 / 9** | 7 / 6 / 10 | 8 / 11 / 12 | **9 / 8 / 11** | 8 / 13 / 15 | 14 / 13 / 13 |
| MMLU-Pro valid format | 78.8% | 90.8% | **99.2%** | 92.1% | 99.6% | **98.8%** | 98.8% | 98.8% |
| dev_math, frozen scorer | 1.3% | 1.3% | **15.3%** | 32.0% | 21.3% | **34.0%** | 43.3% | 52.7% |
| dev_math relaxed (informational) | 10.7% | 17.3% | **38.7%** | 46.7% | 49.3% | **48.0%** | 59.3% | 59.3% |
| dev_math A(1024) / A(2048) | 0.0 / 0.0 | 0.0 / 0.7 | **3.3 / 8.0** | 4.0 / 13.3 | 4.7 / 10.0 | **5.3 / 15.3** | 4.0 / 14.7 | 5.3 / 20.0 |
| dev_math valid format | 7.3% | 8.7% | **33.3%** | 55.3% | 44.7% | **63.3%** | 67.3% | 82.0% |
| dev_math mean tokens | 4,958 | 5,344 | **4,645** | 4,353 | 3,793 | **3,920** | 3,526 | 3,417 |
| dev_math mean tokens, correct / incorrect | 3,894 / 4,973 | 2,338 / 5,385 | **2,609 / 5,014** | 2,674 / 5,144 | 2,297 / 4,199 | **2,862 / 4,465** | 2,952 / 3,965 | 2,945 / 3,941 |
| dev_math tokens per correct | 371,880 | 400,795 | **30,294** | 13,604 | 17,780 | **11,529** | 8,137 | 6,488 |
| dev_math truncated | 13.3% | 32.7% | **19.3%** | 13.3% | 11.3% | **10.7%** | 4.7% | 4.7% |
| MMLU-Pro truncated | 0.4% | 2.5% | **0.4%** | 0.4% | 0.4% | **0.8%** | 0.4% | 0.0% |
| Thought opened twice in a row, both suites | 20 | 0 | **0** | 0 | 0 | **0** | 0 | 0 |

Paired differences, arm minus baseline in points, 10,000 bootstrap draws over items:

| Arm | against | MMLU-Pro non-math | dev_math |
|---|---|---:|---:|
| `stock_w3_act_g32` | `stock_w3_mse_g32` | +5.0 [-1.2, +11.2] | +14.0 [+8.7, +20.0] |
| | `stock_w3_ptq_g32` | +30.4 [+23.8, +37.5] | +14.0 [+8.0, +20.0] |
| | `stock_w4_attn_down_mse` | -7.5 [-13.3, -1.7] | -6.0 [-13.3, +1.3] |
| | `stock_w4_ptq_g64` | -12.5 [-19.2, -5.8] | -28.0 [-36.7, -20.0] |
| | bf16 | -15.4 [-21.7, -9.2] | -37.3 [-46.0, -28.7] |
| `stock_w4_attn_down_act` | `stock_w4_attn_down_mse` | -2.9 [-7.9, +2.5] | +12.7 [+4.0, +21.3] |
| | `stock_w4_attn_down` | +6.2 [+0.0, +12.5] | +2.0 [-6.0, +10.0] |
| | `stock_w4_ptq_g64` | -7.9 [-14.2, -1.2] | -9.3 [-18.0, -0.7] |
| | bf16 | -10.8 [-17.1, -4.6] | -18.7 [-27.3, -10.0] |

- **`act` does what it is built to do.** On uniform `W3 g=32` it gives up 0.25 points of plain weight error against `mse` (4.46% against 4.21%) and cuts the activation-weighted error from 6.28% to 4.02%. Probe KL falls from 0.268 to 0.216 nats, in all four categories.
- **Uniform `W3 g=32`: `dev_math` moves off the floor.** 23 of 150 with the frozen scorer against 2 (+14.0 points, interval above zero), the relaxed reading 38.7% against 17.3%, valid format 33.3% against 8.7%, truncation 19.3% against 32.7%. MMLU-Pro is 50.8% against 45.8%; that interval covers zero.
- **Mixed grid (3.684 bpw): `act` gives back the boxed answers `mse` lost.** `dev_math` 34.0% against 21.3% (+12.7, interval above zero), and against 32.0% with absmax scales. Valid format is 63.3% against 44.7%. The relaxed reading is flat (48.0% against 49.3%), so the gain is format, as the loss under `mse` was. MMLU-Pro is 55.4% against 58.3% under `mse`; the interval covers zero.
- **Only 84 layers change on the mixed grid,** and their activation-weighted error falls less than on the uniform grid (`gate_proj` 5.45% to 4.81%), because the inputs of `gate_proj` and `up_proj` are the most even of the seven kinds. Probe KL falls from 0.121 to 0.115.
- **Probe KL does not rank `dev_math`.** `stock_w4_attn_down_mse` is closer to the teacher than `stock_w4_attn_down` on every probe line and 10.7 points worse on boxed `dev_math`. KL on teacher text says nothing about whether the student ends with `\boxed{}` on its own text.
- **Both `act` grids stay under the zero-shot `W4 g=64` snap** on both suites, with intervals below zero.
- One sampling seed per variant, 240 and 150 prompts. No correction for multiplicity: these are descriptive diagnostics.

**Saved calibration** (`hf://buckets/johannn05/edgethink-runs/calibration/act_full/`, bucket read back as private; each file was hashed on the job's disk, copied, and hashed again from the bucket before `checksums.json` was written):

| File | Bytes | SHA-256 |
|---|---:|---|
| `activation_moments.safetensors` | 3,937,720 | `976045f44a68d834f4a6648629afa639c179da818810c0b772c98ea6dc63248a` |
| `stock_w3_act_g32.clip_factors.safetensors` | 121,604,560 | `3dba1512d9fb384421ee4b317ae0149607f6f7ad0d86e34eacebd1bde8346bfd` |
| `stock_w3_mse_g32.clip_factors.safetensors` | 121,604,560 | `2d0b302661cf0e346a0ace6b3aff96d738a93213d29bbb876aa8a4814880939f` |
| `stock_w4_attn_down_act.clip_factors.safetensors` | 34,418,080 | `07efb08dd06862b2588c3b34248f06f68b82ac12f251261ffa95e489c10e12e5` |
| `stock_w4_attn_down_mse.clip_factors.safetensors` | 34,418,080 | `2c6e137376559add3c95c0e3aa97caca1208d0042f7441c362cdbd9f64299769` |

- Keys are `<module path>.clip_factor_index`, one `uint8` per group (258 layers at group size 32, or the 84 `W3` layers at 64); the metadata holds the factors, the group size, the bits and the calibration of each kind. `quantization.mixed_precision.load_clip_factors` reads a file and `snap_weight_at_factors` snaps from it with no search.
- **The factors belong to the stock weights.** Applied to trained master weights they are a starting scale policy, not that master's optimum.
- **Reproducible:** `stock_w4_attn_down_act` was snapped in both jobs. Moments, clipping factors and the SHA-256 of the 258 snapped tensors (`c8a33105639ca3d5...`) are identical.

### 4. Task 2: `QUASAR-QAT/gemma-4-E4B-it-QUASAR-W4A16-G64` (evaluation only)

Revision `2847dd018aec5d82a823c0d9ce3ceff609c17f9a`. Metadata was read first, with no weight: `config.json`, the card, the three safetensors headers, the tokenizer and the chat template. The repository's scripts were not run.

- **License and provenance:** the card says `license: apache-2.0` with `license_link` to `google/gemma-4-E4B-it`, `base_model_relation: quantized`, `quantized_by: QUASAR-QAT`, and cites arXiv:2608.13966. The repository holds no `LICENSE` file. The stock model's Hub license is `apache-2.0` too. The card says the checkpoint "was healed against the BF16 teacher for 626M tokens: one epoch over ~398k prompts self-distilled" from the BF16 model, with fp32 master weights. The base commit and the prompts are not disclosed, so overlap with the dev suites cannot be excluded.
- **Eligibility:** an external baseline and nothing else. It is a published third-party QAT result on the same model. `AGENTS.md` lists "Someone else's work passed off as the participant's" among what disqualifies a submission, and has reused published work named in `builds_on`. Nothing here reuses it: it is never a starting point, a teacher or a source of scales.
- **Scope and scheme:** compressed-tensors 0.18.0 `pack-quantized`, one config group, 4-bit symmetric integers, group size 64, `memoryless_minmax`, no zero point stored. Exactly the 258 decoder linears this project quantizes are packed, at the stock shapes. The embeddings, the per-layer linears and the vision and audio towers stay BF16. The 36 unused `k_proj` and `v_proj` weights of layers 24 to 41 are absent. Scales are stored in F16; Google's and ours are BF16.
- **Template and tokenizer:** `chat_template.jinja` is byte-identical to the stock one, and the tokenizer gives the stock ids on all 710 prompts. The server reported 0 prompt-token mismatches.

Bits per weight on one denominator (`precision_audit.py`, from headers):

| Checkpoint or grid | Quantized linears | bpw, 258 decoder linears | bpw, text model | bpw, with vision and audio | Packed MB, whole model | Weight files on the Hub, MB |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 0 | 16.000 | 16.000 | 16.000 | 15,882.2 | 15,992.6 |
| Google `W4` QAT | 343 | 4.500 | 9.883 | 10.247 | 10,171.3 | 11,513.9 |
| **QUASAR `W4` QAT `g=64`** | **258** | **4.250** | **9.880** | **10.244** | **10,168.5** | **10,168.8** |
| our `W4 g=64` | 258 | 4.250 | 9.880 | 10.244 | 10,168.4 | |
| `w4_attn_down` | 258 | 3.684 | 9.585 | 9.967 | 9,893.2 | |
| `W3 g=32` | 258 | 3.500 | 9.489 | 9.876 | 9,803.7 | |
| `W3 g=64` (active) | 258 | 3.250 | 9.359 | 9.754 | 9,682.2 | |

- QUASAR sits on the grid of our `W4 g=64`: the same 258 layers, the same group size, 4.250 bpw. Its three shards hold 10,168,801,748 bytes, 2,066.7 MB of them packed linears. Google's file is 1,345 MB larger, 1,342 MB of that the tied output embedding stored twice; it also packs 85 more linears, at group size 32.

**Evaluation** (`hf_jobs_vllm.py`, unchanged; the same image, flags, chat template, sampling settings and per-row seeds as every other row): vLLM 0.32.0 loaded it without a change, `MarlinLinearKernel`, server ready in 190 s, 710 of 710 answered, 1,068,824 tokens, 9 truncated.

| | bf16 | Google `W4` QAT | `stock_w4_ptq_g64` | **QUASAR `W4A16 g=64`** |
|---|---:|---:|---:|---:|
| bits per weight, 258 decoder linears | 16.000 | 4.500 | 4.250 | **4.250** |
| dev_math, frozen scorer (150) | 52.7% | 35.3% | 43.3% | **52.0%** |
| dev_math relaxed (informational) | 59.3% | 58.0% | 59.3% | **55.3%** |
| dev_math valid format | 82.0% | 53.3% | 67.3% | **82.7%** |
| dev_math A(1024) / A(2048) | 5.3 / 20.0 | 5.3 / 14.0 | 4.0 / 14.7 | **6.0 / 19.3** |
| dev_math mean tokens | 3,417 | 3,905 | 3,526 | **3,538** |
| dev_math mean tokens, correct / incorrect | 2,945 / 3,941 | 2,897 / 4,455 | 2,952 / 3,965 | **2,880 / 4,251** |
| dev_math tokens per correct | 6,488 | 11,052 | 8,137 | **6,804** |
| dev_math truncated | 4.7% | 13.3% | 4.7% | **6.0%** |
| IFEval, prompt level (160) | 79.4% | 83.8% | 79.4% | **81.9%** |
| MMLU-Pro non-math (240) | 66.2% | 64.2% | 63.3% | **65.0%** |
| engineering / chemistry / physics | 14 / 13 / 13 | 13 / 13 / 13 | 8 / 13 / 15 | **12 / 14 / 13** |
| MMLU-Pro valid format | 98.8% | 99.2% | 98.8% | **97.9%** |
| BFCL tool use (160) | 83.1% | 83.8% | 86.3% | **88.8%** |
| Thought opened twice in a row, four suites | 0 | 0 | 0 | **0** |

| QUASAR minus | dev_math | IFEval | MMLU-Pro non-math | BFCL |
|---|---:|---:|---:|---:|
| bf16 | -0.7 [-8.0, +7.3] | +2.5 [-2.5, +7.5] | -1.2 [-6.2, +3.8] | +5.6 [+1.9, +10.0] |
| Google `W4` QAT | +16.7 [+8.0, +25.3] | -1.9 [-6.9, +3.1] | +0.8 [-4.6, +6.2] | +5.0 [+1.2, +8.8] |
| `stock_w4_ptq_g64` | +8.7 [+0.7, +17.3] | +2.5 [-3.8, +8.1] | +1.7 [-4.2, +7.5] | +2.5 [-1.2, +6.2] |

- **At 4.250 bpw QUASAR is level with BF16 on all four suites** (retention 0.987 on `dev_math`, 1.031 on IFEval, 0.981 on MMLU-Pro, 1.068 on BFCL, where call items are 87.5% against 80.0%).
- **It keeps the answer format the other `W4` rows lose:** valid format 82.7% against 53.3% for Google's checkpoint and 67.3% for our zero-shot snap. Its relaxed reading (55.3%) is not above theirs. Healing bought boxed answers, not more correct arithmetic.
- **IFEval by thinking mode:** 80.0% on, 83.8% off. Mean tokens are 575 on IFEval, 1,634 on MMLU-Pro and 338 on BFCL; nothing is truncated outside `dev_math`.
- One sampling seed, as for every row.

### 5. Task 3: the math corpus and a 55/22/13/10 dry run ($0, CPU)

`mix_design_audit.py` on `artifacts/training_mix/mix_75_25_v4/`, the math pool `pools_v4/math.jsonl` and the generation requests behind it. Report: `artifacts/training_mix/mix_design_audit_v4.json`. No dataset was written and nothing was uploaded.

- **One solution per problem, everywhere.** 5,395 math rows are 5,395 problems. The pool is 5,993 rows of 5,993 problems, the requests 6,700 of 6,700, every one labelled `s0`. No prompt repeats, exactly or after normalization. 545 pool rows are in neither the mix nor the held-out split, 326 of them teacher-correct.
- **"Verified" is not "correct".** 3,094 of the 5,395 math rows (57.3%) carry a teacher answer the grader accepts; 2,301 do not. The mix was filtered on format and length, not on correctness.

Supervised tokens of the math rows (a budget counts a row at or under it, as `A(B)` counts a completion):

| Rows | Count | Min | p10 | p25 | p50 | p75 | p90 | Max | Mean | <= 1,024 | <= 1,536 | <= 2,048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All verified | 5,395 | 71 | 1,058 | 1,738 | 2,888 | 4,274 | 5,701 | 8,186 | 3,160.8 | 497 (9.2%) | 1,088 (20.2%) | 1,689 (31.3%) |
| Teacher-correct | 3,094 | 82 | 934 | 1,538 | 2,599 | 3,852 | 5,160 | 8,135 | 2,856.1 | 378 | 772 | 1,149 |
| Teacher-incorrect | 2,301 | 71 | 1,353 | 2,130 | 3,301 | 4,785 | 6,246 | 8,186 | 3,570.6 | 119 | 316 | 540 |

- 17 math rows render over 8,192 tokens and the trainer drops them.

**Dry run of a 55/22/13/10 mix by supervised tokens** (seed 20261206; at most one row per prompt, no held-out row, no row over the trainer's length; 1,991 repeated tool-calling copies and 2 repeated prompts are refused):

| Draw | Math | General QA | IFEval | Tools | Rows | Supervised tokens | Steps at 4 x 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Primary** | 1,370 rows, 4,306,890 | 1,604 rows, 1,722,765 | 1,842 rows, 1,017,998 | 2,765 rows, 783,071 | **7,581** | **7,830,724** | **948** |
| Math <= 2,048 supervised tokens | 1,689 | 842 | 944 | 1,394 | 4,869 | 3,979,200 | 609 |
| Math teacher-correct | 1,487 | 1,604 | 1,842 | 2,765 | 7,698 | 7,830,733 | 963 |
| Math teacher-correct and <= 2,048 | 1,149 | 572 | 593 | 914 | 3,228 | 2,620,166 | 404 |

- **General QA binds the primary draw.** All 1,604 QA rows are used, which caps the total at 7,830,750 supervised tokens. Shares land within 0.0001 of the targets. 796 of the 1,370 math rows are teacher-correct.
- **The 137 held-out rows are the same split** (53 math, 39 tools, 35 IFEval, 10 QA), and none is in the mix by id, by prompt or by math problem, so a held-out KL stays comparable to Runs A, B and C.
- **Steps:** the same arithmetic gives 2,051 for Run C's mix, which is what Run C ran.
- **Not stratified by thinking mode,** and the tool-calling rows that remain after the refusals supply 974,974 supervised tokens, so tools cannot pass about 12% of a mix this size without repeats.

### 6. Compute and credit

| Job | Hardware | Running seconds | Cost |
|---|---|---:|---:|
| `act_sanity`: moments, one snap, the probe | Hugging Face Jobs, 1 x `rtx-pro-6000` | 148 | $0.11 |
| `act_full`: moments, six snaps, the probe, two served variants | Hugging Face Jobs, 1 x `rtx-pro-6000` | 1,229 | $0.94 |
| QUASAR on 710 prompts | Hugging Face Jobs, 1 x `rtx-pro-6000` | 421 | $0.32 |
| **Total** | | **1,798 GPU seconds (0.50 GPU-hours)** | **$1.37** |

- **Against the plan:** Task 1 $1.05 (planned $1.20 to $1.80, cap $4), Task 2 $0.32 (planned $0.40 to $0.60), Task 3 $0.
- **Modal: $0 this round.** `modal billing report --start 2026-12-01 --end 2026-12-05 --resolution d --json`, read at 03:30Z: $67.28, unchanged ($12.67 on 2 December, $54.62 on 3 December). About **$132.72 of the $200 of credit** is left.
- **Hugging Face Jobs, all nineteen jobs of the account:** 10,511 seconds on `rtx-pro-6000` at $2.75/h, **$8.03**, in fifteen jobs, plus the four H200 jobs of Gate 2 ($1.77), $9.80 in all.
- **Balance:** the API exposes no balance, so the remainder is arithmetic: about **$141.97 of the 150 credits** if the H200 jobs went to the first $10, about $140.20 if they did not. The billing page is authoritative.
- **No multi-GB transfer through the workstation.** The stock model and QUASAR's checkpoint came from the Hub inside the jobs. The largest files fetched are the three completion files (9 to 11 MB each); the clip-factor files (312 MB together) stay in the bucket.
- **Nothing is running:** `hf jobs ps` and `modal container list` are both empty (read at 03:30Z).

### 7. Deviations and loose ends

- **The calibration target was raised from 200,000 to 220,000 rendered tokens** when the first draw gave 151 rows, under the 160 to 200 asked for. This was before any moment was collected.
- **Moments are over every token position of a row,** prompt and answer, since the layers see both. The probe scores assistant tokens only.
- **The probe is 32 rows of the mix's own 137-row held-out split,** so it is training-domain and unseen by any run, as asked, and it is small: 3 tool rows and 4 IFEval rows.
- **The absmax and `mse` rows were not served again.** Their scores are from the earlier sweep jobs. Their errors and probe KL are from today's snaps, which match the earlier snap reports.
- **`act_sanity` was a job of its own** ($0.11), so that the hooks, the weighted search on the GPU and the probe were seen to work before the larger job.
- **QUASAR's F16 scales are loaded as BF16.** Every row here is served with the same flags, including `--dtype bfloat16`, and vLLM logged 102 warnings of the cast. The card recommends `--dtype float16` to keep its scales exact, and reports the Machete kernel on vLLM 0.28; vLLM 0.32.0 chose Marlin. The numbers above may sit slightly under what the card's own setup would give.
- **QUASAR's card reports no base commit and no training prompts.** It lists IFEval and math benchmarks among its own evaluations. Treat its `dev_math` and IFEval rows as possibly exposed.
- **A launcher test wrote into the working tree.** Before the real job, a test of `hf_jobs_act_calibration.py` left two directories of 8-byte stand-in files under `artifacts/gate4_mixed_sweep/`, where the job's results go. They were removed before the results arrived; no real file existed there yet. The runner now takes `--sweep-dir` and the tests pass a temporary one.
- **Two subagents did the metadata audit of Task 2 and the corpus audit of Task 3 in parallel;** I read both diffs and the numbers above against their output files before accepting them.
- **`55/22/13/10` is outside the ranges of the existing mixer,** so the dry run has its own seeded draw (`mix_design_audit.py`). It writes ids to the report and no rows.
- **Wiring saved factors into training is not done.** The trainer's quantizer (`quantization/ste.py`) computes absmax scales and is locked; a clipped scale policy for Pilot A or B needs a change there, which needs approval.
- **The Modal secret `edgethink-hf-token` is kept,** as instructed, and was not used.

### 8. Verification

- `python -m pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log`: 644 passed, 2 skipped (both need Halo importable).
- `python scripts/edgethink/gate12_probe.py check-env` on the workstation: 13 pass, 1 fail (`whitehalo_1_3_0`, not installed here), 1 skip, as before.
- All three jobs ended `COMPLETED` with a passing summary; none was retried.
- `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore`, `competition/submission.yaml` and `base_commit` are unchanged; `final_review` is false; `quantization/ste.py` and `export_w3_ptq.py` are unchanged; `precision_grid`, `paths` and `gate5_rollout_floor` are asserted equal before and after the manifest edit; nothing was pushed to `public`; no commit carries a `Co-Authored-By` trailer.

### 9. For the research lead

1. **Activation weighting is the better clipped scale on both pilot grids, by the measure that counts here.** It lowers the activation-weighted error and the teacher KL on held-out rows, and it raises boxed `dev_math` by 14.0 points on `W3 g=32` and by 12.7 points on `w4_attn_down`, both with intervals above zero. MMLU-Pro moves by +5.0 and -2.9, both inside noise.
2. **Pilot A (`W3 g=32`, 3.500 bpw) would start from 50.8% MMLU-Pro and 15.3% `dev_math`,** against 45.8% and 1.3% under `mse`. It is still 12.5 and 28.0 points under the zero-shot `W4` snap.
3. **Pilot B (`w4_attn_down`, 3.684 bpw) would start from 55.4% and 34.0%.** Under `mse` it is 58.3% and 21.3%. If boxed `dev_math` is the target, `act` is the start to take; if MMLU-Pro is, the two are not separable on 240 prompts.
4. **Teacher KL on teacher text is not a proxy for boxed answers.** It ranks `mse` above absmax on the mixed grid while `dev_math` goes the other way. Use it to compare calibrations of one kind, not to pick a grid.
5. **QUASAR shows what healing reaches at `W4 g=64`:** BF16 level on all four suites at 4.250 bpw, 16.7 points of `dev_math` over Google's `W4` QAT and 8.7 over our zero-shot snap. It is evaluation-only. Any `W4`-class result of ours would be read against it.
6. **The math corpus has one solution per problem and 57.3% of them are correct.** A capability-balanced pilot mix of 7,581 rows runs 948 steps; restricted to teacher-correct math it is 7,698 rows and 963 steps, and to short teacher-correct math 3,228 rows and 404 steps.
7. **Open decisions, all yours:** which calibration and which grid the pilots start from, whether the quantizer may take a clipped scale policy for them, and which of the four mixes to build. I changed no grid, no floor and no path.

## Two exploratory pilots under fixed clipping factors: uniform `W3 g=32` to step 400 (paused), and `W4` attention and `down_proj` with clipped `W3` on `gate_proj` and `up_proj` to step 600

- **Timestamp:** 2026-12-04, 04:34Z to 08:07Z for the jobs; this entry written 08:25Z.
- **Commits:** `ff80ea04` (the mix and the bucket-to-Volume copy), `9556856c` (the opt-in quantizer and its pre-checks), `bcfe7e3e` (the resume fix that pre-check 3a asked for); this entry and the manifest note in the commit after them. All pushed to `origin/work` with this entry.
- **What this is and is not:** two exploratory pilots, no precision lock. The locked path (`W3 g=64`, dynamic absmax, 258 decoder linears) is unchanged and its bytes, gradients and refusals are identical to the commit before (`tests/edgethink/test_fixed_clip.py`, and a differential against the previous `ste.py` over 64 cases in the review). `precision_grid`, `paths`, `gate5_rollout_floor`, `halo/`, `scripts/training/`, `pyproject.toml`, `uv.lock`, `submission.yaml`, `base_commit` and `final_review: false` are unchanged. MATH-500 and `reference/` were not read, nothing went to `public`, raw `s(t)`-weighted PCD stays retired, `stock_w4_ptq_g64` was not touched, B2 was not run.
- **Files added:** `quantization/fixed_clip.py`, `configs/edgethink/exploratory/pilot_a_w3_g32_act.json`, `pilot_b1_w4_attn_down_act.json`, `scripts/edgethink/correct_math_mix.py`, `fixed_clip_health.py`, `resume_parity.py`, `manifests/mix_55_22_13_10_correct.json`, `tests/edgethink/test_correct_math_mix.py`, `test_fixed_clip.py`, `test_fixed_clip_checks.py`.
- **Files changed:** `quantization/ste.py`, `quantization/mixed_precision.py` (two public renames), `scripts/edgethink/train_qad.py`, `export_w3_ptq.py`, `launcher_common.py`, `modal_train_eval.py`, `modal_stage_bucket.py`, `mix_design_audit.py`, `configs/edgethink/precision_manifest.json` (`exploratory_diagnostics.fixed_clip_pilots`, `updated_utc`, `updated_by`), and the tests of those.
- **Result in one paragraph:** both GPU pre-checks passed, 3a on its second run after a launcher defect was fixed. **Pilot B1 (3.684 bpw) finished its 600 steps and meets every bar of the Gate 5 rollout floor at step 300 and at step 600**: `dev_math` 49.3%, IFEval 78.1%, MMLU-Pro 62.5%, BFCL 83.8% at step 600, no suite separable from the BF16 teacher on these prompts. **Pilot A (3.500 bpw) is paused at its pinned `checkpoint-400`**: MMLU-Pro is 53.8% on two evaluations of that checkpoint, inside the 52 to 55% gray zone, so the continuation to step 974 was not launched. Spend: $11.73 on Modal against a cap of $15, $1.65 on Hugging Face Jobs against a cap of $4.

### 1. The math audit and `mix_55_22_13_10_correct`

**Audit** (`artifacts/training_mix/math_audit_15b.json`, seed 20261215; the pool holds 3,094 accepted and 2,301 rejected teacher answers). 15 accepted rows read by hand: 15 of 15 are correct. 15 rejected rows: 7 hold the right answer and were refused for its form (6 without `\boxed`, 1 with a box for each part), 4 are real errors of the teacher, 2 have a wrong gold answer where the teacher is right (`train_math/12609`, `train_math_v4/13607`), 2 have a defective prompt, none is truncated. One of the six unboxed rows (`train_math/24607`) matches a gold answer that itself looks wrong. The pool of verified problems is untouched; no rejected answer entered a training row.

**The mix** (`scripts/edgethink/correct_math_mix.py`, seed 20261208, `manifests/mix_55_22_13_10_correct.json`):

| Part | Rows | Supervised tokens | Share | Thinking on / off (tokens) |
|---|---:|---:|---:|---|
| Math, teacher-correct only | 1,514 | 4,304,211 | 55.01% | all on |
| General QA | 1,603 | 1,720,704 | 21.99% | 860,863 / 859,841 (50.03 / 49.97%) |
| IFEval-style | 1,889 | 1,017,355 | 13.00% | 508,663 / 508,692 |
| Tools | 2,779 | 782,599 | 10.00% | |
| **Train** | **7,785** | **7,824,869** | | |

- 0 repeated ids, prompts or problems; 0 held-out rows in train; the longest row is 8,187 tokens.
- The test split is byte-identical to `mix_75_25_v4`'s 137 rows. 0 of 7,785 train rows open with an evaluation prompt (912 are too short for that check). The sealed sets were not read again: the deduplication of v4 is inherited.
- **One epoch is 974 optimizer steps at 4 rows by 2 accumulation steps, not the roughly 963 of the plan.** An equal token split inside IFEval needs 1,284 short thinking-off rows against 605 thinking-on rows, which adds rows. Pilot A's cosine runs over 974.
- `dataset/` is 33,950,981 bytes, uploaded to `edgethink-runs:/datasets/mix_55_22_13_10_correct/dataset` (7 files, SHA-256 checked). Train ids SHA-256 `b2674099ac7fe1583abdac7ccf3713b0ec97a403c74141bb425714e03b2acda7`.

**Staging.** A Modal CPU job (`ap-sovEnazMZsGT0ft4depGTh`, 19.7 s) copied `stock_w3_act_g32.clip_factors.safetensors`, `stock_w4_attn_down_act.clip_factors.safetensors`, `activation_moments.safetensors` and `checksums.json` from the bucket to `/mnt/halo/calibration/act_full/`. Each file matches `checksums.json`. Nothing of that size passed through the workstation.

### 2. The opt-in quantizer

`--exploratory-quantizer <json>` on `train_qad.py` and `export_w3_ptq.py` reads one of two committed files. Without the flag nothing below runs.

- **Group size 32** is accepted only with the opt-in (`EXPLORATORY_GROUP_SIZES`); **bits by module kind** come from the file; **`fixed_clip_factor`** reads one factor per group from the calibration file of the previous entry.
- The scale is `clamp(clip_factor * absmax(W_group) / q_max, min=SCALE_CLAMP_MIN)` in float32, cast to BF16, detached. The factors are fixed; the absmax is the live one, so a group's scale follows its largest weight. The gradient is the identity of `GroupSymmetricQuantizeSTE`, on clamped weights too.
- The factors sit in a non-persistent buffer as `uint8` indices into nine values, so `model.safetensors` keeps the stock BF16 schema.
- **Binding.** `edgethink_quantizer.json` records the file's path, SHA-256 and size, the stock model and revision, a digest of the tensor names and shapes, the grouping axis, group size, bits and scale policy by kind, the scale dtype and floor, and the reference digest. A missing file, another hash or shape, another group size, or a sidecar that records another quantizer raises before any step. The locked path refuses a checkpoint whose sidecar records an exploratory quantizer.
- **Step-0 parity on the real model, all 258 tensors** (Modal CPU, 270 s and 279 s): Pilot A snaps the stock model to digest `846965ed...8834`, Pilot B1 to `c8a33105...51b3`, the digests of `stock_w3_act_g32` and `stock_w4_attn_down_act`. Every fresh launch repeats that check on the GPU before its first step and all five did.
- Tests: 37 in `test_fixed_clip.py` and `test_fixed_clip_checks.py`. Independent review before the first GPU job: four defects found and fixed (the locked path accepted an exploratory checkpoint; `resume_parity.py` could pass a broken resume; a pinned checkpoint could not be resumed; the saturation metric counted weights that BF16 rounding of the scale puts just outside it, so the clamped share is reported beside it).

### 3. GPU pre-checks

**3a, uniform `W3 g=32 ACT`: 50 steps against 25 + 25 resumed, on the pilot's own schedule** (`lr=6e-6`, warmup 40, cosine over 974, 4 x 2, AdamWBF16).

*The first run failed at the resume, on a defect of the launcher, with nothing wrong in the numbers.* On a resume Halo loads the checkpoint as the policy (`resolve_resume_weights_source`), so the loader's check that the stock model snaps to the reference digest ran on trained weights and refused the run (`ap-DiNnAPljy14FNlsVnATq2D`, 807 s, $1.13 at list). Fix in `bcfe7e3e`: a fresh run keeps the live check; a resume needs the sidecar beside its checkpoint to record this quantizer and a start on the reference digest. A test reproduces the failure on the old code. A second review confirmed the fix and found two defects in the new `--first-command` option, also fixed. The check was then run once more from its third command (`ap-RJTEwixUmOs5FSdWu6cnny`, 1,126 s); the two fresh legs are those of the first run, made before the fix, which changes no arithmetic.

| 3a | Result |
|---|---|
| (i) Step-0 snap | digest equal to `stock_w3_act_g32` on both fresh launches; held-out loss at step 0 is 0.2468486726284027 in both |
| (ii) Learning rate | identical at all 50 steps |
| (ii) Continuity | the resumed process took steps 26 to 50; its held-out loss at step 25 reproduces the saved run's to the last digit |
| (ii) Loss, 50 steps against 25 + 25 | **not bit-exact.** Largest difference 0.00109 up to step 25, 0.00149 after it; held-out loss at step 50: 0.14505 against 0.14521 |
| (ii) Optimizer state | not identical: 98% of elements differ, largest difference 0.0021 at step 25 and 0.0013 at step 50 |
| (ii) Snapped tensors | not identical: 0.022% of codes differ at step 25, 0.069% at step 50 |
| (iii) Gradients | finite and non-zero on all 258 wrapped layers at every inspected step |

**The two runs are not bit-identical, and the resume is not the cause.** The two fresh processes, same seed and data order, agree to the last digit for two steps and differ from step 3 on (the first step with a non-zero learning rate is step 2). By step 25, before any resume, their losses differ by up to 0.0011, their held-out loss by 0.00025, and the gradient norm of single steps by more (3.83 against 7.00 at step 7). After the resume the differences are of the same size and the optimizer state is closer than at step 25. This is run-to-run noise of BF16 training on the GPU, amplified by rounding to codes; `full_determinism` is off. It means two launches of a pilot are two samples, not one.

| 3a (iv), 32 probe rows, 52,021 tokens | Step 0 | Step 25 | Step 50 |
|---|---:|---:|---:|
| KL, snapped student from the BF16 teacher | 0.2157 | 0.1540 | 0.1285 |
| KL, master weights from the teacher | 0 | 0.0605 | 0.1140 |
| KL, snapped from its own master weights | 0.2157 | 0.2181 | 0.2279 |
| Weights beyond their scale | 7.325% | 7.325% | 7.325% |
| of those, clamped to the outermost code | 3.295% | 3.295% | 3.295% |
| Mean absmax of a group against step 0 | 1 | 1.000006 | 1.000020 |
| Relative squared error of the snap (weights / activation-weighted) | not measured | 0.0446 / 0.0403 | 0.0446 / 0.0403 |
| Codes changed from step 0 | 0 | 0.069% | 0.190% |
| Held-out loss (137 rows) | 0.2468 | 0.1753 | 0.1451 |

Step 0's KL is the one measured for `stock_w3_act_g32` in the previous entry, on the same rows; the step-0 shares are the stock columns of the step-25 report. No separate job was run for step 0.

**3b, `w4_attn_down ACT`: 5 steps, checkpoint, export, reload** (`ap-xZ3H9UGgev0raRms4QtNWt`, 355 s; vLLM in a Sandbox, `ap-TvZIyJi4Ehraq7bqhfuPRK`, 282 s). Passed.

- Step-0 snap equal to `stock_w4_attn_down_act`. Learning rate 0, 1.667e-7, 3.333e-7, ... as `5e-6` over 30 warmup steps gives. 258 of 258 wrapped layers with a finite non-zero gradient at each of the 5 steps.
- Held-out loss 0.1344 at step 0 and 0.1279 at step 5. Export: 258 of 258 layers on the grid, 174 of them snap to themselves again (the 84 `gate_proj` and `up_proj` layers under a clipped scale do not, as expected).
- KL from the teacher at step 5: 0.1103 snapped, 0.0006 master. Weights beyond their scale 3.641%, as on the stock model.
- vLLM 0.32.0 loaded the export unchanged: server ready in 241 s, sanity prompts passed, 8 of 8 requests answered, 0 prompt-token mismatches.

**Gate:** both checks passed on parity, finiteness and continuity; the one divergence is measured and explained. The pilots were launched.

### 4. Pilot A: uniform `W3 g=32`, fixed `act` clipping factors, 3.500 bpw, to step 400

Stock `google/gemma-4-E4B-it@4ecc2ba6`, `mix_55_22_13_10_correct`, AdamWBF16, 4 x 2, `lr=6e-6`, warmup 40, cosine over one epoch of 974 steps, `--stop-at-step 400` (`ap-DttQWK8CJSKFntZLzH1vvV`, 1,860 s). 3,259,332 supervised tokens seen. Learning rate at the last step 4.066e-6, on the 974-step cosine.

| Pilot A | Step 0 | 100 | 200 | 300 | 400 |
|---|---:|---:|---:|---:|---:|
| Held-out loss (137 rows) | 0.2468 | 0.1314 | 0.1200 | 0.1129 | 0.1084 |
| KL, snapped from the teacher (probe) | 0.2157 | | | | 0.0955 |
| KL, master from the teacher | 0 | | | | 0.1481 |
| KL, snapped from its master | 0.2157 | | | | 0.2068 |
| Weights beyond their scale / clamped | 7.325% / 3.295% | | | | 7.323% / 3.297% |
| Mean absmax against step 0 | 1 | | | | 1.00019 |
| Codes changed from step 0 | 0 | | | | 0.82% |

**Evaluated twice, by accident.** The `rtx-pro-6000` job waited 1,308 s for hardware. A second job on `h200` was submitted as a fallback, to cancel whichever was still queued. The runner's output is buffered when redirected, the watcher saw the second job only once it had finished, and by then the first was running. Both completed. The `rtx-pro-6000` run is the primary, as for every other row of tonight; the `h200` run is a second sample of the same checkpoint and costs $0.58 that was not planned.

| Step 400 | `rtx-pro-6000` (primary) | `h200` (second sample) | Gate |
|---|---:|---:|---|
| MMLU-Pro non-math | 53.8% (129) | 53.8% (129) | >= 55.0%: **missed, inside 52 to 55%** |
| `dev_math` strict | 38.0% (57) | 46.0% (69) | >= 30.0%: met |
| IFEval | 76.2% (122) | 75.0% (120) | >= 74.0%: met |
| BFCL | 83.8% (134) | 83.1% (133) | >= 79.0%: met |
| Thought opened twice in a row | 0 | 0 | 0: met |

**Decision: paused, as the gate rules for the gray zone.** KL and held-out loss are still falling; MMLU-Pro is 53.8% on both samples. The continuation was not launched. `checkpoint-400` is pinned and resumes with `--resume runs/pilot_a_w3_g32_act/pinned/checkpoint-400` on the same schedule (574 steps, about $4.40 on Modal and $0.40 on Hugging Face Jobs).

**The two samples are a measure of evaluation noise.** The same weights, prompts, seeds and sampling settings on two GPU types: `dev_math` differs by 12 items of 150 (20 correct only on `h200`, 8 only on `rtx-pro-6000`; the paired interval of that difference, +1.3 to +14.7, excludes zero), MMLU-Pro has the same total with 52 of 240 items changing sides. A paired bootstrap interval covers the choice of items, not this. Differences of 8 points on `dev_math` between two checkpoints, each run once, are not evidence.

### 5. Pilot B1: `W4` absmax on attention and `down_proj`, clipped `W3` on `gate_proj` and `up_proj`, `g=64`, 3.684 bpw, to step 600

Same stock model, mix, optimizer and batch; `lr=5e-6`, warmup 30, cosine over `max_steps: 600`. Steps 1 to 300 (`ap-SJNT6EuvlSziwi8BJGjFKi`, 1,265 s), evaluation and gate, then 301 to 600 from `checkpoint-300` (`ap-sQh3PziaCoT0uWxQIwiTtM`, 1,341 s). 4,845,177 supervised tokens seen in all.

| Pilot B1 | Step 0 | 100 | 200 | 300 | 400 | 500 | 600 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Held-out loss (137 rows) | 0.1344 | 0.0859 | 0.0795 | 0.0740 | 0.0706 | 0.0683 | 0.0679 |
| KL, snapped from the teacher (probe) | 0.1147 | | | 0.0637 | | | 0.0591 |
| KL, master from the teacher | 0 | | | 0.0426 | | | 0.0422 |
| KL, snapped from its master | 0.1147 | | | 0.0884 | | | 0.0887 |
| Weights beyond their scale / clamped | 3.641% / 1.524% | | | 3.640% / 1.524% | | | 3.640% / 1.524% |
| Mean absmax against step 0 | 1 | | | 1.00010 | | | 1.00012 |
| Codes changed from step 0 | 0 | | | 1.11% | | | 1.24% |

- **Gate at step 300: met.** MMLU-Pro 65.4% (>= 55.0), IFEval 80.0% (>= 74.0), BFCL 83.1% (>= 79.0), 0 stutters, KL falling.
- **Continuity at step 301.** The resumed process reproduces the held-out loss of step 300 (0.0740) and logs learning rates 2.706e-6, 2.693e-6, 2.679e-6 at steps 301 to 303, the values of the 600-step cosine at steps 300 to 302; step 300 had logged 2.720e-6. The last step logs 3.8e-11.
- **Step 600 against step 300:** `dev_math` +6.7 points (-1.3 to +14.7), MMLU-Pro -2.9 (-8.3 to +2.9), IFEval -1.9, BFCL +0.6. Given section 4's two samples, none of these is a change one can claim. Held-out loss and KL moved little after step 300 (0.0740 to 0.0679, 0.0637 to 0.0591).

### 6. The four suites, 710 prompts, one sampling seed per row

Same image, flags, template, sampling settings and per-row seeds as every earlier row. The pilots ran on `rtx-pro-6000` (Hugging Face Jobs), QUASAR too; BF16, Google's QAT, the `W4` snap and Run C ran on H200. Counts of correct items in parentheses. "Relaxed" also accepts a right final answer outside `\boxed{}`; it is informational and no gate reads it.

| | Pilot A, step 400 | Pilot A, step 400, second sample | Pilot B1, step 300 | Pilot B1, step 600 | BF16 | Concise BF16 | Google `W4` QAT | QUASAR `W4 g=64` | `stock_w4_ptq_g64` | Run C `W3 g=64` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bits per weight, 258 linears | 3.500 | 3.500 | 3.684 | 3.684 | 16 | 16 | 4.500 | 4.250 | 4.250 | 3.250 |
| `dev_math` strict | 38.0% (57) | 46.0% (69) | 42.7% (64) | 49.3% (74) | 52.7% (79) | 56.0% (84) | 35.3% (53) | 52.0% (78) | 43.3% (65) | 33.3% (50) |
| `dev_math` relaxed | 42.7% (64) | 49.3% (74) | 52.7% (79) | 54.7% (82) | 59.3% (89) | 58.7% (88) | 58.0% (87) | 55.3% (83) | 59.3% (89) | 36.7% (55) |
| `dev_math` A@1024 | 6.0% | 6.0% | 6.0% | 5.3% | 5.3% | 13.3% | 5.3% | 6.0% | 4.0% | 6.7% |
| `dev_math` A@2048 | 14.7% | 18.0% | 15.3% | 18.7% | 20.0% | 30.7% | 14.0% | 19.3% | 14.7% | 13.3% |
| `dev_math` valid format (a `\boxed{}` answer) | 72.7% | 75.3% | 74.0% | 79.3% | 82.0% | 88.7% | 53.3% | 82.7% | 67.3% | 71.3% |
| `dev_math` mean tokens, correct | 3,163 | 2,964 | 2,858 | 3,027 | 2,945 | 2,182 | 2,897 | 2,880 | 2,952 | 2,964 |
| `dev_math` mean tokens, incorrect | 5,029 | 5,244 | 4,331 | 4,588 | 3,941 | 4,284 | 4,455 | 4,251 | 3,965 | 5,137 |
| `dev_math` tokens per correct answer | 11,369 | 9,120 | 8,677 | 7,738 | 6,488 | 5,548 | 11,052 | 6,804 | 8,137 | 13,239 |
| `dev_math` hit the token limit | 16.0% | 14.7% | 8.0% | 8.7% | 4.7% | 8.7% | 13.3% | 6.0% | 4.7% | 15.3% |
| IFEval | 76.2% (122) | 75.0% (120) | 80.0% (128) | 78.1% (125) | 79.4% (127) | | 83.8% (134) | 81.9% (131) | 79.4% (127) | 74.4% (119) |
| MMLU-Pro non-math | 53.8% (129) | 53.8% (129) | 65.4% (157) | 62.5% (150) | 66.2% (159) | | 64.2% (154) | 65.0% (156) | 63.3% (152) | 46.7% (112) |
| MMLU-Pro valid format (one option letter) | 94.6% | 97.1% | 99.2% | 99.2% | 98.8% | | 99.2% | 97.9% | 98.8% | 97.1% |
| MMLU-Pro hit the token limit | 1.7% | 1.2% | 0.4% | 0.0% | 0.0% | | 0.4% | 0.0% | 0.4% | 2.9% |
| BFCL | 83.8% (134) | 83.1% (133) | 83.1% (133) | 83.8% (134) | 83.1% (133) | | 83.8% (134) | 88.8% (142) | 86.2% (138) | 84.4% (135) |
| Thought opened twice in a row | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gate 5 rollout floor (36 / 74 / 60 / 79, 0 stutters) | MMLU-Pro missed | MMLU-Pro missed | **met** | **met** | | | | | | missed |

Concise BF16 was run on `dev_math` only. The two valid-format rows are different checks and are not comparable: a boxed answer on `dev_math`, a single option letter on MMLU-Pro.

**Paired differences in points, 95% bootstrap interval over items** (`artifacts/gate4_pilots/extras.json`):

| Arm minus baseline | `dev_math` | IFEval | MMLU-Pro | BFCL |
|---|---|---|---|---|
| B1 step 600 minus BF16 | -3.3 (-11.3, +4.7) | -1.2 (-6.9, +4.4) | -3.8 (-9.2, +1.2) | +0.6 (-3.1, +4.4) |
| B1 step 600 minus `stock_w4_ptq_g64` | +6.0 (-2.0, +14.0) | -1.2 (-7.5, +4.4) | -0.8 (-6.7, +5.0) | -2.5 (-6.9, +1.9) |
| B1 step 600 minus QUASAR | -2.7 (-11.3, +6.0) | -3.8 (-9.4, +1.2) | -2.5 (-7.9, +2.9) | **-5.0 (-8.8, -1.2)** |
| B1 step 600 minus Google `W4` QAT | **+14.0 (+5.3, +22.7)** | -5.6 (-11.9, 0.0) | -1.7 (-7.5, +4.2) | 0.0 (-4.4, +4.4) |
| B1 step 600 minus Run C | **+16.0 (+7.3, +24.7)** | +3.8 (-3.1, +10.6) | **+15.8 (+9.2, +22.9)** | -0.6 (-4.4, +3.1) |
| B1 step 600 minus B1 step 300 | +6.7 (-1.3, +14.7) | -1.9 (-6.2, +2.5) | -2.9 (-8.3, +2.9) | +0.6 (-1.2, +3.1) |
| B1 step 300 minus BF16 | **-10.0 (-18.0, -1.3)** | +0.6 (-5.0, +6.9) | -0.8 (-6.2, +4.6) | 0.0 (-3.1, +3.1) |
| B1 step 300 minus Pilot A step 400 | +4.7 (-2.0, +12.0) | +3.8 (-1.9, +9.4) | **+11.7 (+5.4, +17.9)** | -0.6 (-4.4, +3.1) |
| Pilot A step 400 minus BF16 | **-14.7 (-22.7, -6.0)** | -3.1 (-9.4, +3.8) | **-12.5 (-18.3, -6.7)** | +0.6 (-3.8, +5.0) |
| Pilot A step 400 minus `stock_w4_ptq_g64` | -5.3 (-13.3, +2.7) | -3.1 (-10.0, +3.8) | **-9.6 (-15.8, -3.3)** | -2.5 (-8.1, +2.5) |
| Pilot A step 400 minus Run C | +4.7 (-3.3, +12.7) | +1.9 (-5.6, +10.0) | +7.1 (0.0, +14.2) | -0.6 (-4.4, +3.1) |

Reading it:

- **B1 after 600 steps is not separable from the BF16 teacher on any suite, at 3.684 bits per weight.** Its untrained snap (`stock_w4_attn_down_act`) scored 55.4% on MMLU-Pro and 34.0% on `dev_math`; 300 steps took those to 65.4% and 42.7%.
- **B1 is level with the zero-shot `W4` snap at 0.566 fewer bits per weight**, and behind QUASAR only on BFCL.
- **QUASAR is a comparison of training tokens, not of total compute.** It reports 626M training tokens at 4.250 bpw; B1 saw 4.85M supervised tokens and Pilot A 3.26M. Its training prompts are not disclosed.
- **Pilot A is the best uniform `W3` checkpoint so far, and still a `W3`-class model on MMLU-Pro.** Its untrained snap scored 50.8% and 15.3%; 400 steps moved `dev_math` to 38.0 or 46.0% and MMLU-Pro to 53.8%. It is 7.1 points over Run C on MMLU-Pro, with an interval that starts at zero, and 9.6 under the `W4` snap.
- **Long wrong answers remain the cost of `W3`.** Pilot A hits the token limit on 16.0% of `dev_math` and spends 5,029 tokens on a wrong answer; B1 is at 8.7% and 4,588, BF16 at 4.7% and 3,941. A@1024 is 5 to 7% for every model but the concise prompt.

### 7. Pinned checkpoints and exports

Pinned copies sit outside the trainer's rotation, each with its run's `edgethink_quantizer.json` (the calibration file's SHA-256 inside it) and a `pinned_sha256.txt` of every file. Each copy was compared with its source after the copy: identical.

| Volume `edgethink-runs` | `model.safetensors` | `optimizer.pt` | `edgethink_quantizer.json` |
|---|---|---|---|
| `runs/pilot_a_w3_g32_act/pinned/checkpoint-400` | `dba1bb62...a055` | `6e14907a...d3c0` | `de30841e...c2c5` |
| `runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-300` | `e875d78a...8095` | `90147813...ddd0` | `53d5bf25...c910` |
| `runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600` | `533a361a...914d` | `92c436a6...30cc` | `53d5bf25...c910` |

Full digests, with `scheduler.pt`, `rng_state.pth` and `trainer_state.json`: `logs/15b/pin_a.log`, `pin_b1.log`, `pin_b1_600.log`, and `pinned_sha256.txt` in each directory. The calibration files bound by the sidecars: `3dba1512...6bfd` (Pilot A), `07efb08d...12e5` (Pilot B1).

| Snapped export (Volume and bucket `checkpoints/`) | Digest of the 258 snapped linears | `model.safetensors` SHA-256, equal on both sides |
|---|---|---|
| `pilot_a_w3_g32_act_step400` | `07f96ca0...0667` | `684af328...2069` |
| `pilot_b1_w4_attn_down_act_step300` | `89ff8e11...2e17` | `f7c9ac51...19e7` |
| `pilot_b1_w4_attn_down_act_step600` | `33ed86c4...d96f` | `bbf97a08...76e9` |

Each export is 15,882,477,500 bytes of BF16 with 258 of 258 layers on its grid. The copies went Volume to bucket inside Modal (`modal_stage_bucket.py`, 120 to 160 s each), the bucket read back as private before each. The three exports are still in the bucket; they were not needed elsewhere and were left for a rerun of the evaluation.

### 8. Cost

| | Jobs | Billed |
|---|---|---:|
| Modal, GPU and CPU (`modal billing report`, 4 December from 04:00Z, read 08:14Z) | 10 on H200 (7,633 s), 9 on CPU | **$11.73** |
| of which `edgethink-train-eval` / `edgethink-sandboxes` / `edgethink-stage-bucket` | | $10.60 / $0.40 / $0.73 |
| Hugging Face Jobs, 3 on `rtx-pro-6000` (1,402 s) and 1 on `h200` (418 s) | 4 | **$1.65** |

- **Caps:** $11.73 of $15 on Modal, $1.65 of $4 on Hugging Face Jobs. No job ran longer than 31 minutes against the 2-hour limit; the jobs took 3 h 33 min of the 6 hours.
- **Modal in all:** $79.02 billed for the workspace ($12.67, $54.62 and $11.73 on 2, 3 and 4 December), about **$120.98 of the $200 of credit left**.
- **Hugging Face Jobs in all:** $9.80 before tonight, **$11.45** now, by the per-second arithmetic of the jobs' own records; the account's API exposes no balance.
- **What cost more than planned:** the first run of 3a ($1.13 at list); `resume_parity.py` hashing four checkpoints on the GPU container (537 s, about $0.75; it belongs on a CPU job); the second evaluation of Pilot A ($0.58).
- `modal container list` and `hf jobs ps` are empty.

### 9. Verification

- `python -m pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log`: **694 passed, 2 skipped** in 402 s.
- `python scripts/edgethink/gate12_probe.py check-env`: 13 pass, 1 fail (`whitehalo_1_3_0`, as on every workstation run), 1 skip.
- `modal profile current` is `johannabraham72`; `hf auth whoami` is `johannn05`; the bucket read back as private before each use.

### 10. Warnings and open points

- **One seed, one training run per pilot.** Section 3 shows two launches of the same pilot diverge; section 4 shows two evaluations of one checkpoint differ by 8 points on `dev_math`.
- **The pilots' numbers are of BF16 exports served by vLLM.** No packed 3-bit or 4-bit file was written for them, and a layout with two bit widths has no packed runtime here yet.
- **The fixed factors were calibrated on the stock weights.** Absmax moved by 0.01 to 0.02% and the share of clamped weights did not move, so the calibration still describes the weights at these steps. A longer run should keep reporting both.
- **Left as they are, from the two reviews:** `integrations/halo/snapping_sender.py` and `three_way_scorer.py` snap with the locked arithmetic only (neither is on the distillation path); a `-- --resume_from_checkpoint=` override after the recipe bypasses the loader's sidecar check; the sidecar binds the calibration file's path as a string; `resume_from_checkpoint: true` with `overwrite_output_dir: true` in a directory that holds a sidecar and no checkpoint would skip the live step-0 check; `--first-command` does not check that the earlier commands' outputs belong to the current settings.
- **The first two legs of pre-check 3a ran before the resume fix**, the last eight after it. The fix touches the loader's guard only.

### 11. Recommendation

1. **Do not lock uniform `W3 g=32` on tonight's evidence.** At step 400 it is 9.6 points under the `W4` snap on MMLU-Pro with an interval that excludes zero, and it missed the floor it was given. Its losses are still falling, so the continuation is a fair bet of about $4.80, not a likely pass: 400 steps bought 3 points of MMLU-Pro over the untrained snap, and the remaining 574 run on a decaying learning rate.
2. **B1's layout is the first sub-4-bit configuration here that holds the teacher's level on all four suites**, and it meets the Gate 5 rollout floor at both evaluated steps. For the 6 December lock it is the candidate to weigh against `W3`: 3.684 bpw against 3.500, at a cost of a second bit width in the packed format.
3. **Before a lock on B1, two things are missing:** a second seed or a second evaluation of `checkpoint-600` (about $0.35) to put a noise band on its `dev_math` and MMLU-Pro, and a decision on how a two-width layout is packed and served.
4. **Between `checkpoint-300` and `checkpoint-600` nothing separates them.** If only one is kept, `checkpoint-600` finished its schedule and has the lower held-out loss and KL.
5. `stock_w4_ptq_g64` stays the safety net: nothing tonight replaces it without item 3.

## Pilot A to its full epoch, three sampling seeds of Pilot B1, a packed-inference probe in unmodified vLLM, and a GRPO learning-signal pilot

- **Timestamp:** 2026-12-04, 13:16Z to 14:28Z for the jobs; this entry written 14:40Z.
- **Commits:** `5a388b64` (the packed probe, the GRPO signal pilot, the Volume audit job), `6e1efb7f` (the probe finds compressed-tensors' packer in the installed release), and this entry with the allow-list fix in `test_mixed_precision.py` in the commit after them. All pushed to `origin/work` with this entry.
- **What this is and is not:** no precision lock. `precision_grid` (`W3 g=64`), `paths`, `gate5_rollout_floor`, `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore`, `base_commit`, `submission.yaml` and `final_review: false` are unchanged. `stock_w4_ptq_g64` was not touched; raw `s(t)`-weighted PCD stays retired. MATH-500 and `reference/` were not read; nothing went to `public`. No custom kernel was written.
- **Files added:** `scripts/edgethink/packed_probe.py`, `scripts/edgethink/grpo_signal_pilot.py`, `tests/edgethink/test_packed_probe.py`, `tests/edgethink/test_grpo_signal_pilot.py`.
- **Files changed:** `scripts/edgethink/modal_train_eval.py` (`volume-usage`), `tests/edgethink/test_fixed_clip_checks.py`, `tests/edgethink/test_mixed_precision.py` (`packed_probe.py` joins the diagnostic scripts that may name `mixed_precision`), `docs/RUN_LOG.md`.
- **Result in one paragraph:** uniform `W3 g=32` finished its epoch and **stayed at about 53% on MMLU-Pro** (53.8, 52.1, 52.9 at steps 400, 800 and 974), under the 60% rollout floor and 10.4 points under the zero-shot `W4` snap. Three seeds of **Pilot B1 at step 600 average 48.2 / 78.3 / 61.8 / 80.8** (`dev_math` / IFEval / MMLU-Pro / BFCL) and meet the floor on the mean, **but not on every seed**. Against a BF16 run on the same GPU type its gaps on MMLU-Pro (-6.5) and `dev_math` (-6.4) exclude zero, so 15b's "not separable from BF16" does not hold with three seeds. **vLLM 0.32 serves B1's snap unmodified with its `W3` codes inside 4-bit words** (Marlin, 10.07 GiB of weights against 15.36, top-1 agreement 99.1% with the BF16 snap); a native 3-bit layout was refused at weight load. 100 problems x 8 rollouts give **61% (correctness only) and 73% (length-aware) of groups a gradient**; the Day-5 readiness gate fails on format (79.4% against 85%). Spend: about $5.3 on Modal (cap $7) and $3.37 on Hugging Face Jobs (cap $5).

### 1. Pilot A: uniform `W3 g=32`, fixed `act` clipping factors, steps 401 to 974

Resumed from `runs/pilot_a_w3_g32_act/pinned/checkpoint-400` (`ap-s7A2nxPrK9TYuOUpdtMkBc`, 2,662 s): same recipe, mix, clip file (`3dba1512...6bfd`), optimizer, scheduler, RNG and sampler state; the loader checked the pinned sidecar's quantizer and step-0 digest before the first step (the guard of `bcfe7e3e`).

- **Continuity:** the held-out loss at step 400 reproduces the saved run's (0.1084); learning rate 4.057e-6 and 4.047e-6 at steps 401 and 402, below step 400's 4.066e-6, on the 974-step cosine; 1.7e-11 at step 974. 4,583,392 supervised tokens in this leg, 7,842,724 over the epoch.
- **Pinned:** `checkpoint-800` and `checkpoint-974` copied outside the rotation with the run's sidecar; each copy compared file by file with its source: identical.

| Pilot A | Step 0 | 400 | 800 | 974 |
|---|---:|---:|---:|---:|
| Held-out loss (137 rows) | 0.2468 | 0.1084 | 0.0990 | 0.0983 |
| `KL(pT ‖ pQ)`, snapped from the teacher (32 probe rows, 52,021 tokens) | 0.2157 | 0.0955 | 0.0871 | 0.0866 |
| `KL(pT ‖ pM)`, master from the teacher | 0 | 0.1481 | 0.1475 | 0.1475 |
| `KL(pM ‖ pQ)`, snapped from its own master | 0.2157 | 0.2068 | 0.2105 | 0.2104 |
| Same top token as the teacher, snapped | | 92.2% | 92.7% | 92.7% |
| Weights beyond their scale / clamped to the outermost code | 7.325% / 3.295% | 7.323% / 3.297% | 7.323% / 3.298% | 7.323% / 3.298% |
| Mean group absmax against step 0 | 1 | 1.00019 | 1.00026 | 1.00026 |
| Codes changed from step 0 | 0 | 0.82% | 0.97% | 0.97% |
| Relative squared error of the snap, weights / activation-weighted | not measured | 0.0447 / 0.0409 | 0.0447 / 0.0411 | 0.0447 / 0.0411 |

The probe computes `KL(teacher ‖ student)` in each column (`teacher_kl_probe.py`); the third row takes the checkpoint's own master weights as the teacher. Step 0's KL is the stock `stock_w3_act_g32` snap's of the earlier entry on the same rows.

**Four suites, 710 prompts, one sampling seed each** (`rtx-pro-6000` unless marked; step 0 is the untrained snap, measured on `dev_math` and MMLU-Pro only):

| Pilot A | Step 0 | 400 | 400 (`h200` sample) | 800 | 974 |
|---|---:|---:|---:|---:|---:|
| `dev_math` strict | 15.3% | 38.0% | 46.0% | 38.0% | 46.0% |
| `dev_math` relaxed | 38.7% | 42.7% | 49.3% | 43.3% | 48.0% |
| A@1024 / A@2048 | | 6.0 / 14.7% | 6.0 / 18.0% | 6.0 / 15.3% | 5.3 / 17.3% |
| Boxed valid format (`dev_math`) | | 72.7% | 75.3% | 68.0% | 75.3% |
| Mean tokens, correct / incorrect | | 3,163 / 5,029 | 2,964 / 5,244 | 2,870 / 4,985 | 2,985 / 5,335 |
| Tokens per correct answer | | 11,369 | 9,120 | 11,003 | 9,248 |
| `dev_math` hit the token limit | | 16.0% | 14.7% | 18.0% | 18.7% |
| IFEval | | 76.2% | 75.0% | 79.4% | 76.9% |
| MMLU-Pro non-math | 50.8% | 53.8% | 53.8% | 52.1% | 52.9% |
| Option-letter valid format (MMLU-Pro) | | 94.6% | 97.1% | 97.9% | 97.5% |
| BFCL | | 83.8% | 83.1% | 83.1% | 86.3% |
| Thought opened twice in a row | | 0 | 0 | 0 | 0 |

Paired differences of step 974, 95% bootstrap over items (one seed against one seed): against BF16 on `rtx-pro-6000`, MMLU-Pro **-15.4 (-21.7, -9.6)** and `dev_math` **-8.7 (-16.0, -1.3)**; against `stock_w4_ptq_g64`, MMLU-Pro **-10.4 (-16.2, -4.6)**, `dev_math` +2.7 (-6.0, +12.0); against B1 step 600 (three seeds), MMLU-Pro **-8.9 (-14.3, -3.5)**, BFCL **+5.4 (+1.5, +9.4)**; against Run C, `dev_math` **+12.7 (+4.0, +21.3)**, MMLU-Pro +6.2 (-0.4, +13.3); against its own step 400, `dev_math` +8.0 (+0.7, +15.3), MMLU-Pro -0.8 (-6.7, +5.0).

**Reading:** the second half of the epoch lowered the held-out loss by 9% and the snapped KL by 9%, moved 0.15% more codes and left MMLU-Pro where it was. Saturation and absmax did not drift: the fixed factors still describe the weights. The `dev_math` swings between 38 and 46 are the size of section 2's seed noise. Uniform `W3 g=32` ends 7 points under the 60% MMLU-Pro floor and does not reach it by more distillation on this mix.

### 2. Pilot B1, three sampling seeds at steps 300 and 600, and BF16 on the same GPU type

Five jobs on `rtx-pro-6000`, the same image (`vllm-0.32.0-1.3.0`), template, sampling settings (temperature 1.0, top-p 0.95, top-k 64, 8,192 tokens) and scorer as every other row. **Seeds:** the frozen request file gives each row a seed 0 to 239 (by position in its suite); seed 1 is that seed + 100,000 and seed 2 + 200,000, written to `artifacts/generation/retention_seed{1,2}/requests.jsonl` (SHA-256 `2d2db1b2...9b31`, `d14ec035...add5`) with ids, prompts and limits byte-identical to the frozen file (`138ca5da...2eb7`). Seed 0 is the run of 15b.

| | B1 300, s0 | s1 | s2 | **mean ± SD** | B1 600, s0 | s1 | s2 | **mean ± SD** | BF16 `rtx` | BF16 `h200` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_math` strict | 42.7 | 44.0 | 43.3 | **43.3 ± 0.7** | 49.3 | 46.0 | 49.3 | **48.2 ± 1.9** | 54.7 | 52.7 |
| `dev_math` relaxed | 52.7 | 49.3 | 52.0 | 51.3 ± 1.8 | 54.7 | 52.0 | 56.0 | 54.2 ± 2.0 | 62.7 | 59.3 |
| IFEval | 80.0 | 77.5 | 75.6 | **77.7 ± 2.2** | 78.1 | 80.0 | 76.9 | **78.3 ± 1.6** | 81.9 | 79.4 |
| MMLU-Pro non-math | 65.4 | 60.8 | 60.0 | **62.1 ± 2.9** | 62.5 | 63.3 | 59.6 | **61.8 ± 2.0** | 68.3 | 66.2 |
| BFCL | 83.1 | 78.1 | 75.6 | **79.0 ± 3.8** | 83.8 | 78.8 | 80.0 | **80.8 ± 2.6** | 82.5 | 83.1 |
| A@1024 / A@2048 | 6.0 / 15.3 | 4.7 / 20.7 | 6.7 / 18.0 | 5.8 / 18.0 | 5.3 / 18.7 | 4.7 / 18.0 | 4.7 / 18.7 | 4.9 / 18.4 | 7.3 / 20.7 | 5.3 / 20.0 |
| Boxed valid (`dev_math`) | 74.0 | 73.3 | 71.3 | 72.9 | 79.3 | 74.0 | 76.0 | 76.4 | 83.3 | 82.0 |
| Option-letter valid (MMLU-Pro) | 99.2 | 97.5 | 97.9 | 98.2 | 99.2 | 99.2 | 97.1 | 98.5 | 99.2 | 98.8 |
| Mean tokens, correct / incorrect | 2,858 / 4,331 | 2,874 / 4,655 | 2,750 / 4,602 | 2,827 / 4,529 | 3,027 / 4,588 | 2,898 / 4,888 | 2,882 / 4,533 | 2,935 / 4,670 | 2,757 / 3,803 | 2,945 / 3,941 |
| Tokens per correct | 8,677 | 8,799 | 8,769 | 8,748 | 7,738 | 8,636 | 7,538 | 7,971 | 5,911 | 6,488 |
| `dev_math` hit the limit | 8.0 | 10.0 | 8.7 | 8.9 | 8.7 | 14.0 | 6.0 | 9.6 | 1.3 | 4.7 |
| Stutters | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gate 5 floor (36 / 74 / 60 / 79) | met | BFCL 78.1 | BFCL 75.6 | met on the mean (BFCL exactly 79.0) | met | BFCL 78.8 | MMLU 59.6 | met on the mean | | |

**Paired differences, 95% bootstrap over items of the per-item mean correctness of B1's three seeds** against each baseline's single run (10,000 draws). An interval that includes zero does not establish equivalence: it says these prompts do not separate the two.

| B1 step 600 (3 seeds) minus | `dev_math` | IFEval | MMLU-Pro | BFCL |
|---|---|---|---|---|
| BF16, `rtx-pro-6000` (same hardware) | **-6.4 (-12.4, -0.4)** | -3.5 (-8.5, +1.5) | **-6.5 (-11.1, -2.2)** | -1.7 (-5.6, +2.3) |
| BF16, H200 | -4.4 (-10.4, +1.6) | -1.0 (-6.0, +4.2) | **-4.4 (-8.9, -0.1)** | -2.3 (-6.3, +1.7) |
| Google `W4` QAT | **+12.9 (+5.8, +20.0)** | **-5.4 (-10.6, -0.2)** | -2.4 (-6.9, +2.4) | -2.9 (-7.3, +1.7) |
| QUASAR `W4 g=64` | -3.8 (-10.7, +3.3) | -3.5 (-8.3, +1.2) | -3.2 (-7.9, +1.5) | **-7.9 (-11.5, -4.6)** |
| `stock_w4_ptq_g64` | +4.9 (-1.8, +11.8) | -1.0 (-6.9, +4.8) | -1.5 (-6.3, +3.1) | **-5.4 (-9.2, -1.7)** |
| Run C `W3 g=64` | **+14.9 (+7.6, +22.2)** | +4.0 (-1.9, +10.0) | **+15.1 (+9.4, +21.0)** | -3.5 (-8.1, +1.0) |
| B1 step 300 (3 seeds) | **+4.9 (+0.7, +9.1)** | +0.6 (-2.3, +3.5) | -0.3 (-3.2, +2.8) | **+1.9 (+0.2, +3.5)** |

Concise BF16 (`dev_math` only, H200): 56.0% strict, 58.7% relaxed; B1 step 600 is 7.8 points under it on the three-seed mean (not bootstrapped: that run has no per-item record in the same layout). Step 300 against BF16 `rtx`: `dev_math` -11.3 (-17.6, -4.9), MMLU-Pro -6.3 (-10.7, -1.9).

- **QUASAR is a comparison of supervised recovery-training tokens, not of compute:** B1 saw 4.85M supervised tokens against QUASAR's reported 626M, about 129 times fewer. Neither run's total compute is known here, and QUASAR's prompts are not disclosed.
- **The duplicate 38.0% / 46.0% of Pilot A at step 400 (15b).** Both jobs read the same request file from the bucket (SHA-256 `138ca5da...2eb7`, the frozen file, so the same per-row seeds), the same job description (concurrency 96, model from the bucket) and the same client code (`68ab88d4...`), in the same image, and both were scored locally by the same `sympy` grader requiring `\boxed{}`. The only difference is the GPU: `rtx-pro-6000` and `h200`. A seed fixes the sampler's random draws, not the logits, and the two GPUs compute slightly different logits; the token streams part early (median at token 140; 7 of 150 `dev_math` completions are identical) and from there they are independent samples. The 8-point gap is sampling noise of the size this section measures, not a grading or seeding difference.
- **BF16 itself moves:** 54.7 / 81.9 / 68.3 / 82.5 on `rtx-pro-6000` against 52.7 / 79.4 / 66.2 / 83.1 on H200.

### 3. Packed inference in unmodified vLLM 0.32 (`packed_probe.py`, B1 step 600)

One `rtx-pro-6000` job (`6b12c67c5f905d980055aaca`, 539 s, $0.41), the private bucket its only mount. The first submission (`6b12c4f3dccc34da944dade8`, 10 s, $0.01) stopped at its own import check: the image ships compressed-tensors 0.17.0, which keeps `pack_to_int32` in `compressed_tensors.compressors`, not where the probe looked. The probe now searches the package and records the module it used.

**Packing.** The codes and BF16 scales of the 258 linears were recomputed from the pinned `checkpoint-600` master weights (staged to the bucket for this job, `533a361a...914d`, equal to the pinned copy) under B1's quantizer and its clip file; **258 of 258 dequantize to the snapped export byte for byte.** The list of modules left in BF16 is derived from our module manifest: 762 names, equal to QUASAR's list. Both representations were packed with compressed-tensors' own `pack_to_int32`; in both, 258 of 258 layers unpack to their codes and dequantize (`codes x BF16 scale`, rounded to BF16) to the export byte for byte. Every BF16 scale is exactly representable in F16 (0 of 60,784,640 change), and an F16 dequantization gives the same BF16 weights (0 changed), so the choice of scale dtype loses nothing on this checkpoint.

| | Snapped BF16 export | W3 codes in 4-bit words | Native W3/W4 (two config groups) |
|---|---:|---:|---:|
| Numerical precision, 258 linears | 3.684 bpw (56.6% of weights on 7 levels) | 3.684 bpw | 3.684 bpw |
| Storage precision, 258 linears | 16 bpw | **4.250 bpw** | **3.797 bpw** (ten 3-bit codes per 32-bit word) |
| `model.safetensors` | 15,882,477,500 B | 10,168,791,300 B | 9,948,589,692 B |
| Packed linears | | 2,066,677,760 B | 1,846,476,800 B |
| vLLM 0.32 load | yes | **yes, `MarlinLinearKernel`** | **refused** at weight load |
| Weights in GPU memory (vLLM log) | 15.36 GiB | **10.07 GiB** | |
| KV cache at 0.85 utilization | 61.86 GiB, 1,156,694 tokens | 67.05 GiB, 1,253,766 tokens | |
| Model load (cold, with graph capture) | 142 s | 151 s | |
| Throughput, 32 prompts x 1,024 tokens, offline batch | 986 tok/s | **1,216 tok/s** | |
| Parity with the BF16 export, 8 prompts, 1,520 positions | | top-1 agreement **99.1%**; 8 of 8 greedy continuations identical; mean abs log-prob difference **0.071** over 29,909 shared top-20 tokens, max 1.36 | |

- **The W3-in-W4 file is QUASAR's format byte for byte in size** (10,168,801,748 B for QUASAR): the same 258 layers in 4-bit words with BF16 scales per 64. vLLM cannot tell that 56.6% of its weights use only 7 of the 15 levels, so the storage and the speed are those of `W4`, and the model is B1's.
- **Native 3-bit was refused, not by the scheme but by the layout.** vLLM accepted the 3-bit config group and chose `HummingLinearKernel` for it, then failed `assert param_data.shape == loaded_weight.shape` while loading the merged `gate_up_proj` (`load_merged_column_weight`): compressed-tensors 0.17 packs 3-bit codes ten per word, and vLLM's parameter for 3-bit has another shape. Making them agree means changing the packing, which is outside this probe.
- **The log-probability differences are not zero although the weights are equal:** Marlin's GEMM and the BF16 GEMM add in different orders. No BF16-against-BF16 repeat was run, so how much of the 0.071 the batch layout alone would give is not measured.
- The packed checkpoints lived only in the job's `/tmp` and were deleted after their check (`temporary_checkpoints_deleted: true`); none was uploaded.

### 4. GRPO learning signal: 100 problems x 8 rollouts from B1 step 600

**Problems** (`grpo_signal_pilot.py requests`, seed 20261216): the pool is every problem of the two verified math request files (`train_math`, `train_math_v4`), 6,647 after leaving out 53 held-out problems; 0 share a text or a source index with a `dev_math` item, and every gold answer reads back through the grader. The sealed sets were not read: the pool's deduplication against them is that of the files. The ground truth is the dataset's gold answer; the teacher's verdict is recorded only. **Of the 100: 54 the BF16 teacher answered correctly, 32 it answered wrongly, 14 where it hit the token limit** (pool: 3,094 / 2,301 / 1,252). Requests SHA-256 `16f513b6...9d5b`.

**Generation:** `rtx-pro-6000` (`6b12c5045f905d980055a564`, 620 s, $0.47), concurrency 256, 8,192 tokens, Gemma 4 sampling defaults, a distinct seed per rollout. 800 of 800 answered, 2,826,338 tokens, 6,730 tok/s. Step 300 was not run: the three-seed means of steps 300 and 600 are 4.9 points apart on `dev_math`, more than the 3-point rule for running both.

| B1 step 600, 800 rollouts | Value |
|---|---|
| pass@1, strict / relaxed | 52.5% / 57.6% |
| pass@8, strict / relaxed | 78.0% / 81.0% |
| Groups all wrong / mixed / all right (strict) | 22 / 61 / 17 |
| ... relaxed | 19 / 56 / 25 |
| pass@1 / pass@8 by teacher verdict: correct, wrong, truncated | 75.5 / 98.1%, 18.4 / 46.9%, 42.0 / 71.4% |
| **Groups with a non-zero advantage**, correctness only / length-aware | **61% / 73%** |
| Group reward SD, mean / median / p90 (correctness only) | 0.253 / 0.331 / 0.484 (39 groups at 0) |
| ... length-aware | 0.218 / 0.257 / 0.458 (27 groups at 0) |
| Batch reward SD (the `BatchScaledGroupAdvantages` divisor) | 0.4997 / 0.4518 |
| Largest reward of a wrong completion, both arms | 0.0 (no reward for a short wrong answer) |
| Tokens, all: mean / median / p90 | 3,533 / 3,001 / 7,569 |
| Tokens, correct / incorrect: mean | 2,856 / 4,281 |
| **Correct completions longer than 2,048 tokens** | **63.6%** |
| Hit the token limit | 8.0% |
| Thought opened twice in a row | 0 |
| Day-5 readiness gate (`evaluate_day5_grpo_readiness_gate`) | **not ready** for either arm: valid format 79.4% against 85%; all-wrong 22% (limit 60%) and gradient-carrying 61% / 73% (minimum 25%) pass |

**A round of 2,000 problems x 8 = 16,000 rollouts** at this throughput and mean length: about **8,600 s (2.39 h) and $6.57** on one `rtx-pro-6000` (200 s of server start, the rest generation). That is over the 2-hour limit of one job: two jobs of 1,000 problems, about $6.8 with the second start.

### 5. Modal Volume and spend

**Volume `edgethink-runs`** (`volume-usage`, a read-only CPU job, 14:28Z): about **781 GiB**. `runs/` 572.1 GiB, `checkpoints/` 192.7 GiB, `hf/` 15.3 GiB (the stock model's blobs), `datasets/` 0.3, `generation/` 0.3, `calibration/` 0.1, the rest under 0.1 each.

| Could be freed if space is needed (nothing deleted) | GiB | Why it is redundant |
|---|---:|---|
| `runs/15b_precheck_3a/`, `runs/15b_precheck_3b/` | 190.9 | the pre-checks' training runs and snaps; their results are in this log and `logs/15b/` |
| `runs/pilot_a_w3_g32_act/checkpoint-800`, `checkpoint-974`; `runs/pilot_b1_w4_attn_down_act/checkpoint-300`, `checkpoint-600` | 117.3 | the rotation's own copies of four pinned checkpoints, identical by SHA-256 |
| `checkpoints/pilot_a_w3_g32_act_step0`, `pilot_b1_w4_attn_down_act_step0` | 29.6 | untrained snaps, reproducible from the stock model and the committed configs |
| `checkpoints/pilot_*_step{400,800,974,300,600}` | 74.1 | snapped exports; each also in the bucket |
| Older runs (`qad_w3_g128_v3`, `qad_w3_g128_v4_from838`, `qad_w3_g64_v3_diag`, `qad_w3_g64_v4_from838` = Run C) | 117.3 | superseded runs; Run C's master is the reference of earlier diagnostics: a decision for you |

**Archived with hashes:** five pinned checkpoints (Pilot A 400, 800, 974; B1 300, 600), each with its quantizer sidecar and a 14-line `pinned_sha256.txt` checked against its source; the calibration directory with `checksums.json`; the mixes with their manifests.

**Bucket:** the account's private storage reached its limit (97.1 GB) when the step-974 export was copied. The copy of B1's master weights staged for the packed probe (15.9 GB, a duplicate of the pinned `checkpoint-600`, its job finished) was removed from the bucket, and the copy succeeded on the second try. The bucket now holds 97.1 GB again; the next export needs another removal. Candidates: the snapped exports already scored (`pilot_a_w3_g32_act_step400`, `step800`, `pilot_b1_w4_attn_down_act_step300`, each also on the Volume).

| Spend of this prompt | Billed | Cap |
|---|---:|---:|
| Modal (`modal billing report`, 4 December from 13:00Z, read 14:30Z; the 14:00 hour is not complete) | **$5.24** (train-eval $4.48, stage-bucket $0.76) | $7 |
| Hugging Face Jobs, 10 jobs on `rtx-pro-6000`, 4,415 s, by the jobs' records | **$3.37** | $5 |

- **Modal in all:** $84.26 billed for the workspace ($12.67, $54.62, $16.98 on 2, 3 and 4 December), about **$115.74 of the $200 left**, less what the 14:00 hour still adds (the last jobs ended 14:28Z; at most a few cents of CPU).
- **Hugging Face Jobs in all:** $14.82 by the jobs' records; the account's API exposes no balance.
- `modal container list` and `hf jobs ps` are empty.

### 6. Verification

- `python -m pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log`: **710 passed, 2 skipped** after the allow-list fix (the first full run failed one test, `test_the_locked_grid_is_not_what_this_helper_changes`, on `packed_probe.py` reading `mixed_precision.module_kind`).
- `python scripts/edgethink/gate12_probe.py check-env`: 13 pass, 1 fail (`whitehalo_1_3_0`, as on every workstation run), 1 skip.
- `modal profile current` is `johannabraham72`; `hf auth whoami` is `johannn05`; the bucket read back as private before each use.
- An independent review of the probe and the pilot script before the GPU jobs: no defect in the numbers; seven risks fixed (reports published after each step, timeouts under the job's limit, the packer checked before the copy, process groups killed on a timeout, packed checkpoints deleted after use, QUASAR's field set for the scheme, a refusal to run uncommitted probe files) and two in the pilot (groups counted by reward spread, the length budget read from the reward's config).

### 7. Limitations

- One training run per pilot; three sampling seeds for B1 and one for everything else. Section 2's seed SD (2 to 4 points per suite) applies to every single-seed row.
- The baselines' paired intervals compare B1's three-seed mean per item with one run of the baseline, which understates the baseline's own noise.
- Pilot A at step 0 was measured on two suites only.
- The packed probe served one checkpoint, on 8 parity prompts and 32 throughput prompts, offline: not the evaluation server, not the 710 prompts.
- The GRPO pilot is one checkpoint and 100 problems; its projection assumes the same concurrency and lengths.

### 8. Recommendation for the 6 December lock

1. **Uniform `W3 g=32` should not be the flagship.** A full epoch left it at 52.9% on MMLU-Pro, 7 points under the floor, and the second half of the epoch did not move it. A post-lock student-trajectory OPD investigation is defensible as a side study, on Pilot A's pinned `checkpoint-974`, because KL is still falling and BFCL is at 86%; it should not hold up the lock.
2. **Lock B1's layout (`W4` on attention and `down_proj`, clipped `W3` on `gate_proj` and `up_proj`, 3.684 bpw numerically) if a sub-4-bit grid is wanted,** with `checkpoint-600` as the starting point: it meets the rollout floor on the three-seed mean and beats step 300 on `dev_math`. Say plainly that it is about 6 points under BF16 on MMLU-Pro and `dev_math` on the same hardware, and that it does not meet the floor on every seed.
3. **Ship it in the W3-in-W4 container.** It loads in unmodified vLLM with Marlin, costs QUASAR's 4.25 bits of storage, and matches the BF16 snap at 99.1% top-1. The bit budget on disk is then `W4`'s; the 3.684 bpw is a statement about the codebook, not the file. Native 3-bit storage needs a packing vLLM accepts, which is engineering, not a lock decision.
4. **Before GRPO round 1, fix the format rate.** 20.6% of rollouts end without a boxed answer and the readiness gate fails on it, while 61 to 73% of groups already carry a gradient and 64% of correct answers sit above the 2,048-token budget the length arm acts on. A round of 16,000 rollouts is about $6.6 on Hugging Face Jobs in two jobs.
5. `stock_w4_ptq_g64` stays the safety net.

## The competition flagship lock on Pilot B1, storage cleanup, GRPO from the lock with a run-start reference, 16,000 shared Round-1 rollouts, and a blueprint for a uniform-W3 OPD study

- **Timestamp:** 2026-12-04, 16:20Z to 18:50Z for the jobs; this entry written 19:04Z.
- **Commits:** `c66c54b2` (GRPO on B1's quantizer, the reference guards, the format floor at 0.75, `verify-storage`, `grpo-b1-smoke`), `26a1abec` (amendment §10 and the manifest lock), and this entry in the commit after them. All pushed to `origin/work` with this entry.
- **Authorized and done:** the competition flagship lock on B1 (§10 of the amendment, `precision_grid`, `paths.path_c`); the Day-5 valid-format floor from 0.85 to 0.75; the listed deletions on the bucket and the Volume, after hash checks.
- **Unchanged:** `halo/`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore`, `base_commit`, `submission.yaml`, `final_review: false`, `docs/preregistration.md`, `gate5_rollout_floor`, `stock_w4_ptq_g64`, every pinned checkpoint, `calibration/`, the Run A/B/C runs. Raw `s(t)`-weighted PCD stays retired. MATH-500 and `reference/` were not read; nothing went to `public`.
- **Files added:** `configs/edgethink/recipes/grpo_path_b_b1_step600.yaml`.
- **Files changed:** `scripts/edgethink/train_grpo.py`, `launcher_common.py` (`exploratory_loader`, `require_reference_start` and `STEP0_SNAP_KEY` moved there from `train_qad.py`), `train_qad.py`, `modal_train_eval.py` (`verify-storage`, `grpo-b1-smoke`), `objectives/efficiency_reward.py` (`DAY5_MIN_VALID_FORMAT_RATE`), `configs/edgethink/competition_edgethink.yaml`, `configs/edgethink/precision_manifest.json`, `docs/COMPETITION_AMENDMENT_EDGETHINK.md`, and the tests of those.

### 1. The lock (no GPU)

**Scope: the competition flagship only, not a global research lock.** `precision_grid` now describes B1, and the uniform `W3 g=64` grid moves whole, amendment §9 included, under `precision_grid.uniform_w3_research_branch`. It stays the code's default grid (`launcher_common.QUANTIZER`) and the grid of both QAD recipes. Pilot A (`W3 g=32`, pinned at 400, 800, 974), the `W3 g=128` ablation ladder and Run C stay as they are.

| B1 | |
|---|---|
| Grid | `W4` absmax on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `down_proj`; `W3` with fixed `act` clipping factors on `gate_proj`, `up_proj`; group size 64, BF16 scales |
| Clip file | `stock_w4_attn_down_act.clip_factors.safetensors`, SHA-256 `07efb08d...12e5`, 34,418,080 bytes |
| `paths.path_c` | `edgethink-runs:/runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600`, `model.safetensors` `533a361a...914d`; snap of its export `33ed86c4...d96f` |
| Numerical codebook, 258 linears | 3.684 bpw (56.6% of their weights on 7 levels) |
| Storage, 258 linears | 4.250 bpw: `W3` codes in 4-bit `compressed-tensors` words; 10,168,791,300 bytes; 10.07 GiB of weights in vLLM 0.32.0 with Marlin; 1,216 against 986 tok/s on a 32-prompt batch |
| Whole model, numerical / stored | 9.967 / 10.244 bpw (7,940,842,112 parameters in the file) |
| Three sampling seeds, `rtx-pro-6000` | `dev_math` 48.2 ± 1.9, IFEval 78.3 ± 1.6, MMLU-Pro 61.8 ± 2.0, BFCL 80.8 ± 2.6; 0 of 2,130 completions open the thought twice |
| Against BF16 on the same GPU type | MMLU-Pro -6.5 (-11.1, -2.2), `dev_math` -6.4 (-12.4, -0.4): not equivalent, and no claim of equivalence is made |

**Day-5 readiness gate.** Valid format at least **0.75** (pre-registered 0.85); all-wrong groups at most 0.60 and gradient-carrying groups at least 0.25, unchanged. Anchors: the BF16 teacher's own `dev_math` format, 82.0% and 83.3% in its two runs; QUASAR 82.7%; B1 step 600's 800 pilot rollouts 79.4%, with 61% / 73% of groups carrying a gradient. In `objectives.DAY5_MIN_VALID_FORMAT_RATE`, `competition_edgethink.yaml`, the manifest (`day5_readiness_gate_amendment`) and §10; §4.5 says where it was amended. The tests pin 0.75 as inclusive (0.7499 fails) and keep the 0.85 failure case as an explicit argument.

### 2. Storage

**Verified before anything was deleted** (`verify-storage`, a read-only Modal CPU job, 247 s): all five pinned checkpoints (Pilot A 400, 800, 974; B1 300, 600) match their `pinned_sha256.txt` file for file and carry `edgethink_quantizer.json`; each of the four rotation copies (`runs/pilot_a_w3_g32_act/checkpoint-{800,974}`, `runs/pilot_b1_w4_attn_down_act/checkpoint-{300,600}`) is identical to its pinned copy and holds no other file; the Volume originals of the four bucket exports hash to the digests recorded when they were copied (`684af328...`, `37e632f9...`, `f7c9ac51...`, `fb308bb9...` for Pilot A step 400, step 800, B1 step 300 and Run C's master at `runs/qad_w3_g64_v4_from838/checkpoint-2051`). The job and its test fail on a changed file, an extra file or a missing sidecar.

| | Before | Deleted | After |
|---|---:|---|---:|
| Bucket `johannn05/edgethink-runs` (private) | 97.1 GB | `checkpoints/pilot_a_w3_g32_act_step400`, `..._step800`, `checkpoints/pilot_b1_w4_attn_down_act_step300`, `checkpoints/runC_master_bf16` (4 x 15.9 GB) | 33.45 GB in its 302 files; `hf buckets info` still reports 49.4 GB (the deleted bytes do not appear to be reclaimed yet) |
| Volume `edgethink-runs` | 781 GiB | `runs/15b_precheck_3a/`, `runs/15b_precheck_3b/` (190.9 GiB); the four rotation copies (117.3 GiB); `checkpoints/pilot_a_w3_g32_act_step0`, `checkpoints/pilot_b1_w4_attn_down_act_step0` (29.6 GiB) | **443.1 GiB** |

Kept in the bucket: `checkpoints/pilot_b1_w4_attn_down_act_step600` and `checkpoints/pilot_a_w3_g32_act_step974`, `calibration/act_full/`, datasets, reports. On the Volume: every `pinned/` directory, the Run A/B/C runs and exports, `calibration/`, `datasets/`, `hf/`. Volume after cleanup: `runs/` 263.8 GiB (pinned checkpoints 146.5, the four older QAD runs 117.3), `checkpoints/` 163.0 (eleven snapped exports), `hf/` 15.3, the rest under 1.

### 3. GRPO from the lock: the reference audit and the smoke

**Where Halo's KL reference comes from.** `scripts/training/grpo/offline.py` loads a separate reference only when `OfflineGRPOTrainer.requires_ref_model` holds, which is native expert LoRA. For a full fine-tune with `kl_beta` 0.02 and no adapter, `_load_kl_reference` returns `None` and the trainer, in its constructor and before any update, sweeps reference log-probabilities from `self.model` (`_precompute_reference_logps`, `_score_reference_batch`), stores them in its datasets' `ref_per_token_logps` column and checkpoints them for a resume. `self.model` is the wrapped B1 student, whose forward uses the snapped weights. So the reference is the snapped B1 policy at step 0, not the unsnapped master weights, and no runtime patch of the reference is needed. The launcher now enforces it: it refuses a reference Halo loads beside the policy (`refuse_separate_reference`) and, before the first step, requires the sweep to have happened and the column to be in the datasets (`verify_run_start_reference`). An independent review read Halo's code the same way.

**The B1 binding in `train_grpo.py`.** The recipe names the exploratory quantizer, the start checkpoint and that checkpoint's snap digest. The student is wrapped as `train_qad.py --exploratory-quantizer` wraps it: the clip file's SHA-256, size and shapes are checked before anything is snapped; the start checkpoint's sidecar must record the same quantizer and a start on its calibration's reference snap; before any step the wrapped model must snap to `33ed86c4...d96f`. A resume must come from a checkpoint whose sidecar records this quantizer and that start. The locked recipe refuses a model or a resume whose sidecar records an exploratory quantizer. Arm parity: the two arms of the B1 recipe differ only in the reward and the output directory; `--check-parity` refuses any other difference, the quantizer and the start digest included. Four new tests and two changed in `test_training_launchers.py`, two new in `test_fixed_clip_checks.py`; a review found no defect in the numbers, and four of its points were fixed before the GPU job.

**Smoke on one Modal H200** (`grpo-b1-smoke`, 643 s), on the 100 problems x 8 rollouts of B1 step 600 from the previous entry (`datasets/grpo_signal_b1_step600/groups.jsonl`, SHA-256 `85fb51a0...bed3`). Everything was written to the container's disk; nothing was added to the Volume but the records.

| | Control | Control, resumed from step 1 | Flagship |
|---|---:|---:|---:|
| Readiness gate (local, amended floor) | PASS: all-wrong 0.22, gradient 0.61, format 0.794 | | PASS: 0.22, 0.73, 0.794 |
| Start snap | `33ed86c4...d96f`, equal to the export's | not compared (a resume) | equal |
| Separate reference loaded | no | no | no |
| Advantages checked (`verify_offline_advantages`) | 61 groups, 488 rows of 488 | 488 of 488 | 73 groups, 584 rows of 584 |
| Groups dropped as degenerate | 39 | 39 | 27 |
| **KL(policy ‖ reference), step 1** | **0.0** (mean and max) | | **0.0** |
| KL, step 2 (after one update) | 0.00014 mean, 0.00019 max | identical | 0.00027 mean, 0.00056 max |
| Loss, step 1 / step 2 | 0.1593 / 0.5695 | 0.5695 | -0.1292 / 0.3283 |
| Wrapped layers with a finite, non-zero gradient | 258 of 258 at both steps | 258 | 258 at both steps |
| Peak VRAM reserved | 91.6 GB | 91.6 GB | 91.9 GB |

- **Resume:** the process resumed from `checkpoint-1` logged at step 2 the loss 0.569459080696106, gradient norm 0.2421875, learning rate 5e-7 and KL values of the uninterrupted run, digit for digit; the reference scores came back from the checkpoint.
- **Export:** the control's step-2 checkpoint exported under B1's quantizer with 258 of 258 layers on the grid (snap `75441a7c...dcd44`).
- **Rewards of wrong completions:** 0.0 under both arms on all 800 pilot rollouts (previous entry).
- **Gate:** passed on every item; Task 4 was launched.

### 4. Round 1: 2,000 problems x 8 rollouts from B1 step 600

**The draw** (`grpo_signal_pilot.py requests --problems 2000 --seed 20261217`, `artifacts/grpo_round1/selection.json`): from the 6,647-problem verified pool (`train_math` and `train_math_v4`, the 53 held-out problems removed, 0 problems sharing a text or a source index with `dev_math`; both pools were deduplicated against MATH-500 and AIME when built, `manifests/dedup_report.json`, and the sealed sets were not read). **976 problems the BF16 teacher answered correctly, 667 it answered wrongly, 357 where it hit the token limit.** The ground truth is the dataset's gold answer, never the teacher's. 31 of the 2,000 are also among the 100 of the signal pilot. Requests SHA-256 `eb40db8f...2bbd`; two halves of 1,000 problems (`106734fa...cb2e`, `91117fab...4f91c`).

**Generation:** two `rtx-pro-6000` jobs in parallel (`6b12f756dccc34da944e6523`, `6b12f7635f905d980056554e`), the snapped export `checkpoints/pilot_b1_w4_attn_down_act_step600` from the bucket, concurrency 256, Gemma 4 sampling defaults, 8,192 tokens, one seed per rollout. 4,088 s and 4,080 s, $3.12 each. **16,000 of 16,000 answered, 0 failed requests, 0 prompt-token mismatches, 0 completions opening the thought twice**; 59,297,886 tokens at 7,632 and 7,675 tok/s; 14,319 stopped, 1,681 hit the limit. Log-probabilities were not requested (the client asks for none, and asking slows generation), so none are stored.

| Round 1, B1 step 600, 16,000 rollouts | Value |
|---|---|
| pass@1, strict / relaxed | 45.9% / 51.4% |
| pass@8, strict / relaxed | 73.8% / 76.2% |
| Groups all wrong / mixed / all right (strict) | 524 / 1,224 / 252 (26.2% / 61.2% / 12.6%) |
| ... relaxed | 476 / 1,151 / 373 |
| pass@1 / pass@8 by the teacher's verdict: right, wrong, truncated | 67.0 / 96.4%, 17.7 / 44.4%, 40.9 / 66.9% |
| **Groups with a non-zero advantage**, control / flagship | **61.2% / 69.7%** |
| Group reward SD, mean / median / p90, control | 0.257 / 0.331 / 0.484 (776 groups at 0) |
| ... flagship | 0.219 / 0.271 / 0.449 (607 groups at 0) |
| Batch reward SD (the advantage divisor), control / flagship | 0.4983 / 0.4482 |
| Largest reward of a wrong completion, both arms | **0.0** |
| Tokens, all: mean / median / p90 | 3,706 / 3,130 / 8,192 |
| Tokens, correct / incorrect: mean | 2,810 / 4,466 |
| Correct completions longer than 2,048 tokens | 60.1% |
| Hit the token limit | 10.5% |
| Valid format (a boxed answer) | **74.46%** |
| **Day-5 readiness gate, amended** | **FAIL on both arms: valid format 74.46% against 75%.** All-wrong 26.2% (limit 60%) and gradient-carrying 61.2% / 69.7% (minimum 25%) pass |

**The gate fails by 0.54 points, and the floor was not moved again.** The 100-problem pilot passed it at 79.4%; the 2,000-problem draw has more problems the teacher could not finish, and those format worst. Of the 4,087 completions without a valid format, 1,681 hit the token limit and 2,406 finished without a boxed answer.

| Teacher's verdict on the problem | Rollouts | Valid format | Hit the limit | Finished without a box |
|---|---:|---:|---:|---:|
| Right | 7,808 | 79.8% | 6.6% | 13.6% |
| Wrong | 5,336 | 72.2% | 11.2% | 16.6% |
| Truncated (no training row) | 2,856 | 64.2% | 19.9% | 15.9% |

By §4.5 a failed gate means no RL stage starts on these rollouts as they are: the options are to adjust the prompt slice or continue distillation. Which of those, and whether a 0.54-point miss is read as a fail, is a decision for the research lead before Prompt 18; nothing was trained on Round 1.

**Archived** on the Volume under `datasets/grpo_round1_b1_step600/`, every file checked by SHA-256 on the Volume side:

| File | What it holds | SHA-256 |
|---|---|---|
| `groups.jsonl` (146 MB) | 2,000 groups as `train_grpo.py --rollouts` reads them: prompt messages, gold answer, 8 completions with text, token count, truncation | `08b14f95...352b` |
| `grades.jsonl` (4.8 MB) | per rollout: problem, the teacher's verdict, seed, tokens, finish reason, truncation, valid format, strict and relaxed correctness, the control and flagship rewards | `fb51000e...9383` |
| `requests.jsonl` | the 16,000 rendered requests with their seeds | `eb40db8f...2bbd` |
| `part1/completions.jsonl`, `part2/completions.jsonl` (272 and 274 MB) | the engine's records: text, token ids, finish reason, truncation, prompt-token check; copied bucket to Volume, checked against the bucket's `checksums.json` and the local digest | `5e394bb3...23dc`, `81401958...c6f3` |
| `manifest.json`, `report.json`, `selection.json` | counts, generation statistics, the statistics above, the draw | `43fc3dfd...3f90`, `ff4ca4b8...db8c`, `cb5ec000...8e10` |

The same completions stay in the bucket under `generation/grpo_round1_b1_step600_part{1,2}/`. A re-check after the archive: the five pinned checkpoints still match their hash lists.

### 5. Blueprint: a bounded uniform-`W3` cached student-trajectory OPD study (read-only, no GPU)

A side study on the research branch. Nothing of B1, its recipe or its rollouts is touched; no `W3` job was run.

**1. The trainer is reused as it is.** `train_qad.py` in `halo_trainer` mode runs Halo's `DistributedTeacherDistillationTrainer` with the frozen BF16 teacher (`google/gemma-4-E4B-it@4ecc2ba6`) loaded beside the student. Its loss (`qad_w3_g64.yaml`: `distill_loss: kl_divergence`, `distill_topk: 64`, `use_chunked_distillation_loss: true`) is the forward KL from the teacher's top 64 to the student, computed live on every row, as one mean over a micro-batch's supervised tokens. Rows are chat messages rendered by `configs/edgethink/gemma4_edgethink_train.jinja`. OPD is then a change of data, not of trainer: the math rows become completions sampled from the `W3` student (Pilot A `checkpoint-974`, served from its export with `hf_jobs_vllm.py`) instead of the teacher's, scored by the same live teacher. No teacher logits are cached, and the continued-QAD control differs only in its rows, with the same divergence, top-k and reduction. The student is started with `--exploratory-quantizer configs/edgethink/exploratory/pilot_a_w3_g32_act.json` from the pinned `checkpoint-974`; that path's lineage and step-0 checks are the ones the B1 GRPO run now uses.

**2. Do `W3` completions render back token for token?** Measured on the 150 `dev_math` completions of Pilot A step 974 (and of B1 step 600 for comparison), with the engine's token ids and `evaluation.gemma4_tokenizer.generated_roundtrips` under the training template:

| | Pilot A step 974 (`W3 g=32`) | B1 step 600 |
|---|---:|---:|
| Finished, thought closed: render back | 114 of 118 | 124 of 132 |
| Finished, no thought end: render back | 4 of 4 | 5 of 5 |
| Hit the 8,192-token limit: render back | 10 of 28 | 3 of 13 |
| Opened the thought twice | 0 | 0 |

Two edge cases. A truncated trace whose thought never closed becomes an empty assistant turn (`<|turn>model\n<turn|>`): `assistant_message_from_generated` keeps no content, so the whole trajectory would vanish. A few finished traces fail on tokenization drift: the engine sampled `(` and ` and` as two tokens where re-encoding the text gives one, so the rendered row is a token shorter. The study therefore (a) drops truncated traces from the math rows, or trains them only as raw engine token ids without a closing `<turn|>`, and (b) keeps only rows that render back to the engine's ids (`offline_generation.math_rows` already records `renders_back_to_sampled_tokens`), which loses about 3% of finished traces.

**3. Matched exposure, isolation and cost.**

- **Exposure:** 500 steps of 4 rows x 2 accumulation from Pilot A `checkpoint-974`, at its measured 8,050 supervised tokens a step, about **4.0M supervised tokens**, inside the asked 400 to 600 steps and 3.2 to 4.8M tokens. The control is the same 500 steps of continued QAD on `mix_55_22_13_10_correct` as it is.
- **Rows:** the shares of `mix_55_22_13_10_correct` by supervised tokens (55 / 22 / 13 / 10). The 45% of general QA, IFEval and tools stay the BF16 teacher's rows of that mix, with the same 50/50 thinking split. The 55% of math, about 2.2M tokens, are `W3` student traces: about 1,100 problems of the verified pool x 2 samples, stratified so that passed and failed traces are about equal and problems the teacher failed keep their pool share (35%), then filtered as in point 2.
- **Overlap:** the problems are drawn from the 6,647-problem pool after removing the 53 held-out problems; none shares a text or a source index with `dev_math`, and the pool was deduplicated against MATH-500 and AIME when it was built (`manifests/dedup_report.json`, `onpolicy_pools.fresh_math_problems`). The 137-row held-out split is the mix's own and is used unchanged for the held-out loss.
- **Isolation:** recipe `configs/edgethink/recipes/opd_w3_g32_pilot_a974.yaml` (to be written), data under `artifacts/training_mix/opd_w3_g32/` and `edgethink-runs:/datasets/opd_w3_g32/`, runs under `edgethink-runs:/runs/opd_w3_g32_pilot_a974` and `.../qad_w3_g32_control_pilot_a974`, exports under `checkpoints/opd_w3_g32_*`. Nothing under the B1 paths.
- **Cost, from this week's measurements:** sampling 2,200 `W3` traces at about 4,300 tokens each (Pilot A's `dev_math` mean) on one `rtx-pro-6000` at 6,730 tok/s: about 25 minutes with the server's start, **~$1.2 HF**. 500 training steps at Pilot A's 4.45 s a step plus load and evaluation on one H200: about 45 minutes, **~$3.4 Modal** billed. One 710-prompt evaluation of each: **~$0.37 HF** each. So **~$5.0 for the OPD arm (cap $15)** and **~$3.8 for the control (cap $5)**.
- **Reading:** both arms on the four suites at three seeds each, as B1 was read in the previous entry, with the same-hardware BF16 run as the reference. The question it answers is whether training on its own trajectories moves uniform `W3` from 52.9% on MMLU-Pro towards the 60% floor where more teacher-trajectory distillation did not.

### 6. Cost

| Spend of this prompt | Billed | Cap |
|---|---:|---:|
| Modal (`modal billing report`, 4 December from 15:00Z, read 18:51Z; the 18:00 hour is not complete) | **$1.04** (the H200 smoke about $0.8; storage checks, Volume audit and the bucket fetches the rest) | $3 |
| Hugging Face Jobs, two `rtx-pro-6000` jobs, 8,168 s, by the jobs' records | **$6.24** | $9 |

- **Modal in all:** $85.30 billed for the workspace ($12.67, $54.62, $18.02 on 2, 3 and 4 December), about **$114.70 of the $200 of credit left**.
- **Hugging Face Jobs in all:** $21.06 by the jobs' records; the account's API exposes no balance.
- **Baseten:** nothing was run there for this project; its balance was not read.
- `modal container list` and `hf jobs ps` are empty.

### 7. Verification

- `python -m pytest tests/edgethink/ -v 2>&1 | tee logs/latest.log`: **716 passed, 2 skipped, run in two halves into the same log after one full run stopped on a host MemoryError (0.4 GB of RAM free)**.
- `python scripts/edgethink/gate12_probe.py check-env`: 13 pass, 1 fail (`whitehalo_1_3_0`, as on every workstation run), 1 skip.
- `modal profile current` is `johannabraham72`; `hf auth whoami` is `johannn05`; the bucket read back as private before each use.
- An independent review of the GRPO wiring before the GPU job (section 3).

### 8. Recommendation

1. **The lock stands as authorized:** B1 at `checkpoint-600` is the competition flagship, stored as `W3` codes in 4-bit words. Its distance to BF16 (about 6.5 points on MMLU-Pro and `dev_math`) is stated wherever it is reported.
2. **Round-1 training should not start on these rollouts without a ruling.** The amended gate fails by 0.54 points on format. Two ways that keep the gate meaningful: (a) re-slice the prompts by leaving out the 357 problems the teacher could not finish (the remaining 1,643 groups format at 76.7%), which §4.5 allows as "adjust the prompt slice" and which costs nothing; or (b) rule that the 75% floor applies to the pilot slice it was anchored on. The first is the cleaner reading of the protocol.
3. **The learning signal is there either way:** 61% of groups carry a gradient under correctness only and 70% under the length-aware reward, wrong answers earn nothing, and 60% of correct answers sit above the 2,048-token budget the length term acts on.
4. **The uniform-`W3` OPD study is cheap enough to run beside it** (about $5 and $3.8, section 5), on the research branch only.

## 2026-12-04 — Prompt 18: matched Round-1 offline GRPO on Pilot B1 (correctness-only control against the efficiency-aware flagship) and a three-seed evaluation

### 0. Correction to the Prompt 16 and 17 entries

Both entries describe the 357 problems with the teacher verdict `no_training_row` as problems whose BF16 teacher hit the 8,192-token limit. That is wrong. The label covers every problem the training mix `mix_75_25_v4` holds no row for: **100** whose teacher completion hit the token limit, and **257** whose teacher finished but which were not drawn into the mix. The earlier entries are left as written; this paragraph is the correction.

### 1. The Round-1 slice (ruled post hoc) and its two archives

**Chronology.** The full Round-1 draw (2,000 problems x 8 rollouts of B1 step 600, Prompt 17) failed the amended Day-5 gate on valid format: **74.46%** against the **75%** floor. Only after seeing that did the research lead rule a prompt slice for Prompt 18. The 75% floor was not changed, no single completion was removed from a group, and the 2,000-group dataset on the Volume (`datasets/grpo_round1_b1_step600/`) was left untouched.

- **Rule 1 (the ruling):** drop the problems whose BF16 teacher completion hit the 8,192-token limit. The ruling first named all 357 `no_training_row` problems; when the mislabel above came to light, the research lead chose to drop only the **100** truly truncated ones, and raised this prompt's Modal cap from $24 to **$30**.
- **Rule 2 (also ruled, after the token check below):** drop the groups that hold a completion Halo's chat template cannot represent: thought text with no opening channel, or a channel closed twice. 42 completions in 42 groups; 7 of those groups were already gone under rule 1, so rule 2 drops **35**. It reads the completion's form, not its reward.

| Set | Groups | Rollouts | Valid format | Pass@1 strict | Pass@8 | All-wrong groups | Hit the limit | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training slice `grpo_round1_b1_step600_notrunc` | 1,865 | 14,920 | **76.87%** | 47.98% | 76.09% | 23.91% | 8.08% | 3,530 |
| Archive `excluded_100_teacher_truncated` | 100 | 800 | 33.25% | 8.13% | 30.0% | 70.0% | 56.5% | 7,091 |
| Archive `excluded_35_malformed_channel` | 35 | 280 | 63.57% | 43.57% | 77.14% | 22.86% | 8.21% | 3,411 |

The slice's teacher verdicts: 959 correct, 657 incorrect, 249 `no_training_row` (finished, not drawn into the mix). Gradient-bearing groups (rewards not all alike): control **1,169 (62.7%)**, 9,352 rows, 32,865,560 response tokens; flagship **1,337 (71.7%)**, 10,696 rows, 36,846,886 tokens. No wrong completion gets a reward above 0 in either arm.

Each archive is **a research subset of the same draw and policy, not an independent held-out test**: the filter that made the training slice chose it. The excluded 100 are the hard tail (pass@1 8.1%, 56.5% of rollouts cut at the limit).

| File | Bytes | SHA-256 |
|---|---:|---|
| slice `groups.jsonl` | 130,754,872 | `6b8b6eaf33cfd377d4ca0f30fbf68c4548226a5b68016fa1e87ca0e17b861758` |
| slice `grades.jsonl` | 4,432,203 | `e1e7bb9b1ae18578b1571c0ac8cba33920ff86099b7fe51d63bb28b9e09f3da5` |
| slice `manifest.json` | | `23dfc10e67fd9f6478fb4697f32e1af2c795c0d1b084d5266e45b358884d8c92` |
| excluded 100 `groups.jsonl` | 13,338,300 | `3a0a42c18502847cc27e4d2c125d89e25e70dcd16fc1f61b1f948f496b72266d` |
| excluded 100 `grades.jsonl` | 242,074 | `a98c0bfb0703b1ea069ac39a83ba66dfe8c1423b568af24c2f2649f3b7f58910` |
| excluded 100 `manifest.json` | | `6555929d4af159cec2919663c3513d90ee1d61533df72c106aab0222b5d8fa82` |
| excluded 35 `groups.jsonl` | 2,259,813 | `d8cb1d6a2b2df87fa79c1bc21ea5bc2711c576639e45f65fae91eea9e63f5cd7` |
| excluded 35 `grades.jsonl` | 83,214 | `b814076466d069ff2f2bbca4a097cfb9a73d14179de4c82254a8051cc90f13f6` |
| excluded 35 `manifest.json` | | `b2ad1b10b0f235e77c48520da2a011cd7f254a44e9b8a3971c8c24030e6b767e` |

All three are derived from `groups.jsonl` `08b14f95...352b`, `grades.jsonl` `fb51000e...9383` and `requests.jsonl` `eb40db8f...2bbd` of the full draw, whose hashes were checked unchanged after the split. They are local under `artifacts/` (not tracked) and on the Volume under `datasets/<name>/`. A `verify-storage` job hashed the nine files on the Volume; every hash equals the local one.

**Checks before any GPU training.**

- **Day-5 readiness gate on the exact slice: PASS for both arms.** Valid format 0.7687 (floor 0.75), all-wrong groups 0.2391 (ceiling 0.60), gradient-bearing groups 0.6268 control and 0.7169 flagship (floor 0.25).
- **`--check-parity`: PASS.** The two arms' recipes differ only in `--arm` (the reward) and the output directory.
- **Token alignment (CPU, `grpo-alignment`).** Every completion is tokenized as Halo's offline trainer tokenizes it (`render_offline_grpo_row`, `tokenize_prompt_completions`, right-cut at `max_completion_length` 8,192, EOS appended only when no terminator came before the cut) and compared with the engine's own token ids. The check fails closed on any structural difference.
  - The first run, on all 2,000 groups, found a defect in our row builder: a rollout cut inside its thought (it opens `<|channel>thought` and never closes it) rendered as an **empty** assistant turn, so Halo trained it on almost nothing. Fixed in `build_offline_rows`: the thought is kept as reasoning content and renders as sampled.
  - After the fix, 42 completions were still structural (the malformed channels of rule 2). On the slice: **0 structural**, 94.62% exact (1,111 cut and 13,006 finished), 95 + 365 retokenized (same text, other token boundaries), 343 differing only in whitespace. The check passed.

### 2. The objective that was trained (Halo's offline GRPO, read in `halo/trainers/grpo/objective/offline_loss.py`)

- Per token, `prob_weighted`: `-(exp(log pi_theta) * A)` plus `beta * k3` with `k3 = exp(ref - log pi) - (ref - log pi) - 1`, `beta = 0.02`. `ref` is clamped to at most `log pi.detach() + 5` (`KL_LOGRATIO_CLAMP`). No behaviour-policy ratio and no PPO clip: the rollouts are B1 step 600's, and nothing reweights them as the policy moves away.
- `min_log_prob = -3.0`: on a negative-advantage row, token log-probs below -3 are clamped, so no gradient pushes those tokens lower.
- `loss_type: dapo`: numerator `sum(per_token_loss * mask / group_size)`, normaliser `sum(token_count / group_size)` over the micro-batches of one optimizer step. One step is one group of 8 completions.
- Halo tokenizes each completion on its own (the prompt rendered without a generation prompt, so a completion starts with the `<|turn>model` header), right-cuts it at 8,192 tokens and appends EOS only when no terminator came before the cut.
- The KL reference is the run-start policy, swept by `self.model` (the wrapped, snapped B1 step 600) in the trainer's constructor and stored in each checkpoint (`reference_logps.pt`). A separate reference load is refused (Prompt 17's guard).

### 3. Exposure audit before launch, and the settings shared by both arms

| | Control (correctness only) | Flagship (correctness-gated capped hinge) |
|---|---:|---:|
| Groups after the 2% evaluation split | 1,827 | 1,827 |
| Training groups after `drop_degenerate_groups` | 1,149 | 1,312 |
| Rows (8 per group) | 9,192 | 10,496 |
| Optimizer steps in one epoch | **S_ctrl = 1,149** | **S_flag = 1,312** |
| Learning-rate horizon | cosine over 1,149 steps | cosine over 1,312 steps |
| Supervised completion tokens seen by step 500 | 14,103,080 | 13,680,245 |

Shared: `learning_rate 1.0e-06`, cosine, `warmup_steps 20`, one epoch, batch 1 x gradient accumulation 8, `kl_beta 0.02`, AdamWBF16, `drop_degenerate_groups true`, `dataset_num_proc 1`, batch-scaled group advantages with `std_floor 0.05`, `save_steps 250`, `save_total_limit 2`, `max_completion_length 8192`, `test_size 0.02`. The arms differ only in reward and output directory (`--check-parity`). Each arm runs one natural epoch, so the flagship's cosine is 14% longer and it sees 1,312 groups against 1,149. The pre-registered `S_ctrl` pin was meant to compare the two at an equal step.

**Deviation:** the launcher appends the arm to the output directory, so the runs live in `/mnt/halo/runs/grpo_b1_r1-control` and `/mnt/halo/runs/grpo_b1_r1-flagship`, not `grpo_b1_r1_control` and `grpo_b1_r1_flagship`.

### 4. Training on Modal H200, to step 500, pinned, resumed, and stopped by the research lead

| Leg | App | Steps | Container time | Result |
|---|---|---|---:|---|
| Control 1 | `ap-c0fE5vsOUWxOGAhqBxM6YQ` | 1 to 500 (`--stop-at-step 500`) | 4,616 s | Reference sweep of 9,192 rows (40 min), 500 steps at ~4.2 s; `checkpoint-500` |
| Flagship 1 | `ap-Nb6e8UsQ3S0kT3nr9wo3Af` | 1 to 500 | 4,655 s | Reference sweep of 10,496 rows (44 min), 500 steps at ~3.8 s; `checkpoint-500` |
| Control 2 | `ap-RtKwwSOiJEIeDg8dgg9ATh` | 501 to 1,038 of 1,149 | ~2,200 s | Stopped at 22:56Z by the emergency stop; `checkpoint-750` and `checkpoint-1000` written |
| Flagship 2 | `ap-UrQBL9nuHeCzGuoiuTkzyL` | 501 to 1,000 of 1,312 (stop set at 1,149) | ~2,030 s | Stopped at 22:56Z; `checkpoint-750` written, and `checkpoint-1000` was being written at the stop (treat it as incomplete) |

**Guards, all met.** No separate reference was loaded. KL to the run-start reference was **0 at steps 1 and 2** on both arms (about 5e-5 at step 3). The loader checked the start snap `33ed86c4...d96f` and the B1 quantizer before the first step; `verify_offline_advantages` passed. Each resume restored `reference_logps.pt` from `checkpoint-500` without sweeping again. The learning rate continued the same cosine: control 6.205, 6.192, 6.178 | 6.165, 6.151 (x1e-7) at steps 498 to 502, and flagship 6.986, 6.975 | 6.964, 6.953 at steps 499 to 502. Peak VRAM was not recorded separately; nothing ran out of memory.

**Pinned outside the rotation** (`pin-checkpoint`; each copy compared file by file with its source: `PINNED_IDENTICAL`):

| Pin | `model.safetensors` | `reference_logps.pt` | `trainer_state.json` | `edgethink_quantizer.json` |
|---|---|---|---|---|
| `runs/grpo_b1_r1-control/pinned/checkpoint-500` | `9377c32d...cc17` | `d6015409...3fd9` | `b2e6a85c...3708` | `1d29b579...ae3c` |
| `runs/grpo_b1_r1-flagship/pinned/checkpoint-500` | `3b7512d6...7b3c` | `dd1d8d10...7d92` | `00860022...c12a` | `91a33440...d99c` |

The full list of each pin is its `pinned_sha256.txt`. The pins `pinned/step_matched_ctrl` and `pinned/final` were never made: the runs were stopped first.

### 5. The training curves, steps 1 to the stop (windows of 100 steps)

`KL +/-`: the mean `k3` to the run-start reference on positive- and negative-advantage rows. `log p`: the mean per-token log-prob of the trained completions under the current policy, with the reference's own in brackets. Per-step values: `logs/18/curve_{control,flagship}.csv` (local).

**Control**

| Steps | Loss | Grad norm (max) | LR at end | KL + / - | log p + (ref) | log p - (ref) |
|---|---:|---:|---:|---:|---:|---:|
| 1-100 | -0.0140 | 0.32 (1.8) | 9.88e-7 | 0.005 / 0.004 | -0.206 (-0.203) | -0.232 (-0.226) |
| 101-200 | -0.0290 | 0.47 (3.1) | 9.39e-7 | 0.020 / 0.023 | -0.227 (-0.203) | -0.265 (-0.223) |
| 201-300 | +0.0321 | 1.76 (22.8) | 8.57e-7 | 0.173 / 0.309 | -0.359 (-0.198) | -0.485 (-0.220) |
| 301-400 | +0.0320 | 2.29 (8.1) | 7.47e-7 | 0.214 / 0.412 | -0.426 (-0.198) | -0.616 (-0.223) |
| 401-500 | -0.0438 | 2.44 (12.9) | 6.18e-7 | 0.167 / 0.449 | -0.380 (-0.199) | -0.614 (-0.226) |
| 501-600 | -0.0076 | 3.21 (15.9) | 4.80e-7 | 0.134 / 0.455 | -0.331 (-0.201) | -0.586 (-0.223) |
| 601-700 | +0.0086 | 6.57 (296.0) | 3.43e-7 | 0.177 / 0.488 | -0.357 (-0.200) | -0.630 (-0.218) |
| 701-800 | -0.0598 | 4.02 (23.9) | 2.19e-7 | 0.146 / 0.398 | -0.328 (-0.197) | -0.578 (-0.226) |
| 801-900 | -0.0398 | 3.65 (22.8) | 1.16e-7 | 0.105 / 0.292 | -0.299 (-0.203) | -0.497 (-0.221) |
| 901-1000 | -0.0018 | 3.15 (9.7) | 4.29e-8 | 0.139 / 0.473 | -0.313 (-0.198) | -0.597 (-0.223) |
| 1001-1038 | -0.0098 | 5.26 (22.2) | 2.41e-8 | 0.171 / 0.467 | -0.345 (-0.199) | -0.589 (-0.227) |

**Flagship**

| Steps | Loss | Grad norm (max) | LR at end | KL + / - | log p + (ref) | log p - (ref) |
|---|---:|---:|---:|---:|---:|---:|
| 1-100 | +0.0179 | 0.29 (0.9) | 9.91e-7 | 0.013 / 0.016 | -0.207 (-0.187) | -0.254 (-0.218) |
| 101-200 | +0.0176 | 1.41 (12.9) | 9.53e-7 | 0.120 / 0.210 | -0.322 (-0.193) | -0.429 (-0.217) |
| 201-300 | -0.0005 | 1.75 (7.8) | 8.89e-7 | 0.183 / 0.356 | -0.405 (-0.201) | -0.574 (-0.218) |
| 301-400 | +0.0189 | 1.41 (5.0) | 8.02e-7 | 0.122 / 0.324 | -0.332 (-0.192) | -0.579 (-0.231) |
| 401-500 | -0.0191 | 1.88 (6.2) | 6.98e-7 | 0.129 / 0.371 | -0.322 (-0.192) | -0.562 (-0.222) |
| 501-600 | +0.0049 | 2.73 (33.2) | 5.81e-7 | 0.167 / 0.478 | -0.349 (-0.191) | -0.635 (-0.219) |
| 601-700 | +0.0069 | 2.37 (17.2) | 4.60e-7 | 0.174 / 0.410 | -0.367 (-0.197) | -0.614 (-0.217) |
| 701-800 | -0.0455 | 3.14 (43.5) | 3.41e-7 | 0.177 / 0.483 | -0.373 (-0.195) | -0.669 (-0.223) |
| 801-900 | -0.0018 | 2.70 (34.5) | 2.32e-7 | 0.175 / 0.542 | -0.356 (-0.199) | -0.697 (-0.221) |
| 901-1000 | -0.0182 | 2.88 (20.8) | 1.38e-7 | 0.186 / 0.776 | -0.382 (-0.204) | -0.788 (-0.211) |

**Reading.** Both arms left the start policy between steps 100 and 300: KL rose about a hundredfold and the grad norm about fivefold, and neither came back. Control reached 118 steps with a grad norm above 5 (one at 296); flagship reached 45. The log-prob columns show what moved. Penalised completions became less likely, as the objective intends (-0.22 to about -0.6, and -0.79 for flagship by step 1,000). But **rewarded** completions also became less likely: from -0.20 to between -0.30 and -0.43. The policy did not concentrate on its correct trajectories; it spread mass away from all of its own samples. That fits the objective: offline rollouts with no importance ratio or clip, so negative-advantage push-down keeps acting as the policy drifts. Control's falling learning rate slowed this but did not reverse it. Flagship's negative-row KL was still rising when it was stopped (0.78 at steps 901 to 1,000).

### 6. Step 500 of each arm

**Health and probe** (`checkpoint-health --reference runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600`, one H200 each: control `ap-EjeGWjvspYPJq2B6jiYwqg`, flagship `ap-E8Bkgy4UiUNNQso3bOnkE3`; 32 probe rows of teacher text):

| | B1 step 600 (GRPO step 0) | Control 500 | Flagship 500 |
|---|---:|---:|---:|
| Snapped export on the grid | 258 / 258 | 258 / 258 | 258 / 258 |
| Beyond scale / clamped | 3.640% / 1.524% | 3.640% / 1.525% | 3.640% / 1.525% |
| Mean group absmax against stock / against GRPO step 0 | 1.00012 / 1 | 1.00017 / 1.00005 | 1.00017 / 1.00005 |
| Codes changed from stock / from B1 step 600 | 1.24% / 0 | 1.52% / **0.61%** | 1.53% / **0.63%** |
| `KL(pT ‖ pQ)` snapped from the teacher | 0.0591 | **0.1596** | **0.2890** |
| `KL(pT ‖ pM)` master from the teacher | 0.0422 | 0.0794 | 0.1077 |
| `KL(pM ‖ pQ)` snapped from its master | 0.0887 | 0.1216 | 0.1922 |
| Same top token as the teacher (snapped) | | 92.5% | 92.0% |

Both snaps are further from the teacher than the untrained stock snap (0.1147).

**Evaluation of control step 500** (710 frozen prompts, seed 0, `rtx-pro-6000`, `vllm-0.32.0-1.3.0`, job `6b133f76dccc34da944f924f`, 507 s; export `checkpoints/grpo_b1_r1_control_step500`, model SHA-256 `b6480473...fce3`):

| | Control 500 | B1 step 600 (3-seed mean) | BF16 `rtx` |
|---|---:|---:|---:|
| `dev_math` strict / relaxed | **17.3% / 18.7%** | 48.2% / 54.2% | 54.7% / 62.7% |
| A@1024 / A@2048 / A@4096 | 6.0 / 13.3 / 17.3% | 4.9 / 18.4 / 36.7% | 7.3 / 20.7 / 44.7% |
| Boxed valid format | **31.3%** | 76.4% | 83.3% |
| Mean tokens: all / correct / incorrect | 3,958 / 1,508 / 4,472 | 3,836 / 2,935 / 4,670 | 3,231 / 2,757 / 3,803 |
| Tokens per correct answer (failed attempts included) | **22,837** | 7,955 (pooled) | 5,911 |
| `dev_math` cut at the limit | 6.0% | 9.6% | 1.3% |
| IFEval: all / thinking on / off | 79.4 / 77.5 / 81.3% | 78.3% | 81.9% |
| MMLU-Pro non-math: all / STEM / other | **41.7 / 23.2 / 47.3%** | 61.8% | 68.3% |
| Option-letter valid format | **69.2%** | 98.5% | 99.2% |
| BFCL: all / call / irrelevance | 83.8 / 82.5 / 87.5% | 80.8% | 82.5% |
| Thought opened twice in a row | 1 of 710 | 0 | 0 |

Paired problem-level 95% bootstrap (10,000 draws, B1's three seeds nested in each problem). Tokens per correct answer is a ratio bootstrap: each draw recomputes sum(lengths) / sum(correct) for each model, then their difference.

| Control 500 minus | `dev_math` | IFEval | MMLU-Pro | BFCL | Tokens per correct |
|---|---|---|---|---|---|
| B1 step 600 (3 seeds) | **-30.9 (-37.8, -24.0)** | +1.0 (-3.7, +5.8) | **-20.1 (-25.4, -15.1)** | +2.9 (-0.8, +6.7) | **+187% (+112, +324)** |
| BF16, `rtx-pro-6000` | **-37.3 (-46.0, -28.7)** | -2.5 (-8.8, +3.8) | **-26.7 (-32.9, -20.4)** | +1.2 (-2.5, +5.0) | **+286% (+181, +483)** |
| QUASAR `W4 g=64` | **-34.7 (-43.3, -26.0)** | -2.5 (-8.1, +3.1) | **-23.3 (-29.6, -17.1)** | **-5.0 (-9.4, -0.6)** | **+236% (+142, +407)** |
| Google `W4` QAT | **-18.0 (-26.0, -10.0)** | -4.4 (-10.0, +1.2) | **-22.5 (-29.2, -16.2)** | +0.0 (-4.4, +4.4) | **+107% (+46, +212)** |
| `stock_w4_ptq_g64` | **-26.0 (-34.7, -17.3)** | +0.0 (-6.2, +6.2) | **-21.7 (-28.3, -15.0)** | -2.5 (-7.5, +2.5) | **+181% (+96, +328)** |

**What failed.** Length did not grow and truncation did not rise. Long answers start coherent and then turn into strings of symbols and broken LaTeX (`dev_math-7920`, `dev_math-15498`, `dev_math-18033`), so no final answer is boxed and no option letter is given. Short outputs (IFEval, BFCL) are unchanged. This is a collapse in free generation over long sequences, consistent with the falling log-prob of the model's own trajectories in section 5. The interval is over the evaluation prompts only, with one inference seed for step 500; training was one seed per arm, so this says nothing about training-seed reproducibility.

**Flagship step 500 was not evaluated.** The first attempt failed on the workstation (`OSError: [WinError 1450] Insufficient system resources`, 0.6 GB of RAM free). The Modal client died before any job started, and the HF job then submitted had no model in the bucket and ended in `ERROR` after 26 s (job `6b1342225f905d9800578203`). The second attempt (job `6b1344805f905d9800578cc8`) was cancelled under the emergency stop at 22:57Z, about 5 minutes before its end, as the stop required. Its export is in the bucket (`checkpoints/grpo_b1_r1_flagship_step500`, model SHA-256 `6c453691...3a74`).

### 7. Emergency stop (research lead and user, 22:55Z)

Both training apps were stopped at 22:56Z (`modal app stop -y`): control after step 1,038 of 1,149, flagship after step 1,000 of 1,312. The seven final evaluations were cancelled, and so were the pins of `step_matched_ctrl` and `final` and the health checks of the finals. Kept: both pinned `checkpoint-500`, both step-500 exports on the Volume and in the bucket, the control step-500 evaluation, every training log up to the stop, and the run directories with their rotation checkpoints (`checkpoint-750` and `checkpoint-1000` of each arm; flagship's 1,000 may be incomplete). Nothing was deleted. B1's pinned `checkpoint-600`, Pilot A's checkpoints, the uniform-W3 branch and every Round-1 rollout file are untouched. After the stop, `modal container list` and `hf jobs ps` are both empty.

### 8. Round-2 recommendation: **No-Go**

Round 1 as configured degraded both arms within 300 steps, and the control arm at step 500 is far below its own starting point. A second round on this objective would start from a collapsed policy. The failure is in the objective as configured, not in the reward: the correctness-only control collapsed as clearly as the flagship, and the flagship drifted further on the probe. Before more GPU time on GRPO, the research lead should decide on one of the following; none was tried here:

- an importance ratio with clipping on the offline rollouts (or fresh on-policy rollouts at a short interval);
- a lower learning rate or a larger KL coefficient;
- dropping the push-down on negative rows below a log-prob floor nearer the reference than -3.

Each needs a new pre-registered test against the guards already in place, with an evaluation of step 100 to 250 before any full epoch.

### 9. Costs

- **Modal:** about **$23.80** for this prompt, under the **$30** cap: the workspace's billing report read at 22:58Z gives $109.10 for December against $85.30 at the end of Prompt 17. That covers four training legs (about 13,500 H200 seconds), two health checks, and CPU work: token checks, uploads, `verify-storage`, pins and two copies to the bucket. The report's 22:00Z hour may still be settling.
- **Hugging Face Jobs:** about **$0.58** for three jobs: 507 s, 26 s and about 228 s on `rtx-pro-6000`.
- **Baseten:** none.
- **Bucket:** 34.0 GB before, about 65.8 GB after (the two step-500 exports, 15.9 GB each), private, under the ~97 GB limit.

### 10. Verification and commits

- **Commits:** `b23c592e` (the open-thought fix, the token check, `--stop-at-step` with a forced save, the arm binding on resume, the `grpo-train` and `grpo-alignment` jobs) and `45fe0aca` (`checkpoint-health --reference`), then this entry in the commit after them. Pushed to `origin/work`.
- **Files changed:** `scripts/edgethink/train_grpo.py`, `launcher_common.py`, `modal_train_eval.py`, and the tests `test_training_launchers.py`, `test_modal_train_eval.py`, `test_fixed_clip_checks.py`; `docs/RUN_LOG.md`.
- **Tests:** after `b23c592e`, the affected files passed 98 of 98; after `45fe0aca`, 38 of 38. The full suite, `python -m pytest tests/edgethink/ -v` run in two halves for the workstation's memory (`logs/latest.log`): **720 passed, 2 skipped**. `python scripts/edgethink/gate12_probe.py check-env`: 13 pass, 1 fail (`whitehalo_1_3_0`, as on every workstation run), 1 skip.
- **Scoring scripts (scratch):** the nested-seed and ratio bootstrap scorer reproduced Prompt 16's B1 minus BF16 `rtx` differences (-6.4 / -3.5 / -6.5 / -1.7, intervals equal up to resampling) before scoring step 500.

## 2026-12-05 — Prompt 18b: a stabilized offline-GRPO pilot on B1 (450 groups, both arms, gated at steps 50 and 100)

### 1. Stage 0: bounded storage cleanup

Read-only check first (`verify-storage`, run `18b_verify_before_delete`, exit 0). All seven pinned checkpoints verified against their `pinned_sha256.txt`: both Round-1 `pinned/checkpoint-500`, B1 `checkpoint-300` and `-600`, and Pilot A `checkpoint-400`, `-800` and `-974`. Flagship's trainer copy of `checkpoint-500` is identical to its pin. Both Volume step-500 exports match their recorded hashes: control `b6480473...fce3`, flagship `6c453691...3a74`.

The four rotation checkpoints were listed on the Volume. Control `checkpoint-750` and `-1000` and flagship `checkpoint-750` each hold the 14 files of a complete checkpoint. Flagship `checkpoint-1000` held only `config.json`, `generation_config.json` and `model.safetensors`, with no `trainer_state.json` (written last), no optimizer, no scheduler, no reference log-probs and no tokenizer, so it was incomplete.

Deleted, and nothing else:
- the two step-500 exports from the private bucket, 31.8 GB;
- flagship `checkpoint-1000` from the Volume, about 15.9 GB.

The manifest is `logs/18b/deletion_manifest.json` (local). It records paths, reasons, sizes, the SHA-256 values taken before deletion (incomplete `model.safetensors` `0f7c557c...be74`) and usage before and after. The bucket went from 65.9 to 34.0 GB; the Volume holds 700.6 GB after.

Preserved: both `pinned/checkpoint-500`, both `checkpoint-750`, control `checkpoint-1000`, flagship's trainer `checkpoint-500`, both Volume step-500 exports, B1's and Pilot A's pinned checkpoints, `logs/18/`, and both Round-1 datasets.

### 2. What was trained, framed as one combined test

`configs/edgethink/recipes/grpo_path_b_b1_step600_pilot18b.yaml` starts from the same place as Round 1: B1's pinned `checkpoint-600`, start snap `33ed86c4...d96f`. It changes six knobs together:

| Knob | Round 1 | Pilot |
|---|---|---|
| `loss_type` | `dapo` | `grpo` |
| `kl_beta` | 0.02 | 0.10 |
| Negative-row floor | `min_log_prob` −3 | ramped −0.5 to −0.8 |
| Learning rate | 1e-6 | 5e-7, warmup 10 |
| `max_grad_norm` | Halo default | 0.5 |
| Rows per step | 8 | 16 (gradient accumulation 16) |

The pilot tests this combination. It does **not** attribute an effect to any one knob. `grpo_path_b_b1_step600.yaml` is unchanged.

**Slice.** `random.Random(20261218).sample` of the sorted group ids of the 1,865-group Round-1 slice gives 450 groups and 3,600 rollouts. They hold 76.5% valid format, a pass@1 of 46.7%, and teacher verdicts of 235 correct, 155 incorrect and 60 not drawn into the mix. The manifest records 0 `dev_math` overlap; MATH-500 was not read (the pool was deduplicated when it was built). Files: groups `0d15a568...e438`, grades `ae32db6a...2c10`. They are on the Volume under `datasets/grpo_round1_b1_step600_pilot450/`.

Checks before any GPU: the Day-5 readiness gate passes on both arms (format 0.765, all-wrong groups 0.251, gradient groups 0.611 control and 0.696 flagship); `--check-parity` passes; token alignment finds 0 structural mismatches (3,395 of 3,600 exact).

**Halo semantics, verified.** Tests read Halo's own source.
- `clamp_negative_advantage_logps` floors log-probs on `A < 0` rows only, and passes no gradient below the floor.
- The trainer applies the same clamp to the reference log-probs, which lifts a low reference to the floor.
- `VariableSchedulerCallback` sets the floor at each step's start to `initial + (final − initial) × global_step / max_steps`, which carries across a resume.

In the runs, the floor read −0.5 at step 1, −0.6111 at step 51 (−0.5 − 0.3 × 50/135) and −0.798 at the last step. HF's `grad_norm` is the norm **before** clipping: the norm the telemetry measured after clipping always equalled `min(pre, 0.5)`, within 2.3e-3.

### 3. Training and gates (Modal H200; reference sweep once per arm, restored on each resume)

| Arm | Groups kept / steps | Leg 1 to 50 | Leg 2 to 100 | Leg 3 to end |
|---|---|---:|---:|---:|
| Control | 270 of 441 / 135 | 1,067 s | 549 s | 456 s (to 135) |
| Flagship | 307 of 441 / 154 | 1,133 s | 528 s | 600 s (to 154) |

KL to the run-start reference was 0 at steps 1 and 2 on both arms. Every resume restored `reference_logps.pt` without sweeping again, and continued the cosine and the floor ramp.

**Early-stop gate.** An arm stops if any criterion triggers:
- the 20-step mean of `positive/logps_mean` is under −0.25;
- the 20-step mean of `positive/kl_mean` is over 0.05;
- the snap's teacher KL is over 0.10;
- the 16 `dev_math` probe rows lose 20 points of boxed format against B1;
- 2 or more probe completions collapse into symbols or open the thought twice.

The probe holds 24 rows of the frozen request file, unchanged: 16 `dev_math` and 8 STEM MMLU-Pro, chosen by `sha256(seed:id)`, file `585abccd...33ef`, and never MATH-500. The collapse detector flags 96.8% of Round 1's collapsed completions and 1 of 3,510 healthy ones.

| Gate | `positive/logps` (20 steps) | `positive/kl` | KL(pT‖pQ) | Boxed format vs B1 | Broken | Decision |
|---|---:|---:|---:|---:|---:|---|
| Control 50 | −0.207 | 0.0015 | 0.0601 | +12.5 pp | 0 | continue |
| Flagship 50 | −0.199 | 0.0029 | 0.0600 | +12.5 pp | 0 | continue |
| Control 100 | −0.211 | 0.0030 | 0.0604 | +18.8 pp | 0 | continue |
| Flagship 100 | −0.193 | 0.0064 | 0.0603 | +18.8 pp | 0 | continue |

| 24-prompt probe (`rtx-pro-6000`, seed-0 rows) | `dev_math` boxed / strict | Mean tokens | Cut | MMLU letter / correct | Broken |
|---|---:|---:|---:|---:|---:|
| B1 step 600, seeds 0 / 1 / 2 | 0.688 / 0.25, 0.375, 0.375 | 4,457 / 4,421 / 4,494 | 0 / 3 / 1 | 1.00, 0.875, 0.875 / 0.75, 0.625, 0.625 | 0 |
| Control 50 / 100 | 0.812 / 0.500, then 0.875 / 0.500 | 4,800 / 3,994 | 2 / 1 | 1.00 / 0.875 both | 0 |
| Flagship 50 / 100 | 0.812 / 0.562, then 0.875 / 0.500 | 4,246 / 4,629 | 0 / 2 | 1.00 / 1.00, then 0.875 | 0 |
| Round 1 control 500 (collapsed, for scale) | 0.125 / 0.062 | 5,015 | 1 | 0.50 / 0.25 | 20 |

**Telemetry** (`logs/18b/telemetry_{control,flagship}.csv`, one row per step, the last row kept if a step repeats). Windows of 25 steps:
- Positive-row KL rose only to 0.002–0.007, and current log-probs tracked the reference to the third decimal (control −0.203 against −0.203).
- About 12% of negative-row tokens sat under the floor, falling to 9% as the floor relaxed.
- Each 16-row step held rows of about 15.6 different groups: Halo's sampler shuffles rows across groups instead of keeping a group together.
- The token-weighted net advantage was negative in almost every window, −150 to −620. Failing completions are longer, so under `dapo` normalization the push-down tokens dominate the update.
- `grpo`'s per-row averaging cancels that length bias: its net policy-gradient objective sat near zero and changed sign from window to window. The same rows under `dapo` stayed negative.
- This is consistent with Round 1's collapse, which trained with `dapo`. It is a mechanism, not a proof: the pilot changed six knobs together.

**Health of the finals** (`checkpoint-health --reference` B1 step 600):

| | B1 step 600 | Control 135 | Flagship 154 |
|---|---:|---:|---:|
| On the grid | 258/258 | 258/258 | 258/258 |
| Codes changed from B1 600 / from stock | 0 / 1.24% | **0.076%** / 1.26% | **0.086%** / 1.26% |
| Group absmax against B1 600 | 1 | 1.000004 | 1.000005 |
| KL(pT‖pQ) / KL(pT‖pM) / KL(pM‖pQ) | 0.0591 / 0.0422 / 0.0887 | 0.0603 / 0.0429 / 0.0882 | 0.0603 / 0.0434 / 0.0887 |

Pins, both `PINNED_IDENTICAL`: `runs/grpo_b1_r1b_pilot-control/pinned/final` (`checkpoint-135`) and `runs/grpo_b1_r1b_pilot-flagship/pinned/final` (`checkpoint-154`). Exports: `checkpoints/grpo_b1_r1b_pilot_{control,flagship}_final`, model SHA-256 `58b7e6c6...64fb` and `918e56e5...1af4e`. Both bucket copies were removed after their evaluation.

### 4. Evaluation of the finals (710 prompts, seed 0, `rtx-pro-6000`, `vllm-0.32.0-1.3.0`)

| | Control final | Flagship final | B1 step 600 (3 seeds) | BF16 `rtx` |
|---|---:|---:|---:|---:|
| `dev_math` strict / relaxed | 50.7 / 52.0 | 52.0 / 54.7 | 48.2 ± 1.9 / 54.2 | 54.7 / 62.7 |
| A@1024 / A@2048 / A@4096 | 6.0 / 18.0 / 37.3 | 8.0 / 22.7 / 38.0 | 4.9 / 18.4 / 36.7 | 7.3 / 20.7 / 44.7 |
| Boxed format | 86.0 | 84.0 | 76.4 | 83.3 |
| Mean tokens: all / correct / incorrect | 3,841 / 3,063 / 4,640 | 3,890 / 2,835 / 5,032 | 3,836 / 2,935 / 4,670 | 3,231 / 2,757 / 3,803 |
| Tokens per correct answer (failed attempts included) | 7,582 | 7,480 | 7,955 (pooled) | 5,911 |
| `dev_math` cut at the limit | 9.3 | 12.0 | 9.6 | 1.3 |
| IFEval: all / on / off | 77.5 / 72.5 / 82.5 | 77.5 / 76.3 / 78.8 | 78.3 | 81.9 |
| MMLU-Pro: all / STEM / letter format | 60.4 / 64.3 / 98.3 | 59.2 / 62.5 / 98.8 | 61.8 / 59.5 / 98.5 | 68.3 / 67.9 / 99.2 |
| BFCL: all / call / irrelevance | 83.8 / 81.7 / 90.0 | 84.4 / 82.5 / 90.0 | 80.8 | 82.5 |
| Thought opened twice (of 710) | 0 | 0 | 0 | 0 |

Paired problem-level 95% bootstrap, 10,000 draws, B1's three seeds nested in each problem. Tokens per correct answer uses the ratio bootstrap. Each final had one inference seed, and each arm one training seed.

| Minus | `dev_math` | IFEval | MMLU-Pro | BFCL | Tokens per correct |
|---|---|---|---|---|---|
| Control − B1 600 | +2.4 (−4.2, +9.1) | −0.8 (−5.2, +3.5) | −1.4 (−5.7, +2.9) | +2.9 (−0.4, +6.3) | −4.7% (−18.6, +11.7) |
| Flagship − B1 600 | +3.8 (−2.2, +10.0) | −0.8 (−5.2, +3.3) | −2.6 (−6.8, +1.4) | +3.5 (+0.0, +6.9) | −6.0% (−18.5, +8.9) |
| Flagship − control | +1.3 (−6.0, +8.7) | +0.0 (−5.6, +5.6) | −1.2 (−6.2, +3.8) | +0.6 (−1.2, +2.5) | −1.3% (−16.7, +16.3) |
| Flagship − BF16 `rtx` | −2.7 (−10.7, +5.3) | −4.4 (−10.0, +1.2) | **−9.2 (−14.6, −3.8)** | +1.9 (−1.2, +5.0) | **+26.5% (+5.9, +51.5)** |

**Reading.** As one combination, the stabilization works. No collapse, no stutter, KL around 0.003 against Round 1's 0.2–0.5, and every gate cleared with a wide margin. But it moved the model too little to show a difference. Under 0.1% of codes changed, the teacher KL stayed at B1's value, and every interval against B1 includes zero (flagship's BFCL only touches it). The flagship's efficiency reward did not separate from correctness-only on tokens per correct answer (−1.3%, −16.7 to +16.3).

### 5. Go/No-Go for a full 1,865-group epoch: **No-Go as configured; stop for a decision**

Stability is no longer the blocker, signal is: at these settings, a 4x longer run would most likely stay inside B1's noise. A follow-up worth a decision would keep the stabilizers that address the mechanism above (`grpo` normalization, clipping, a KL term) and raise the update size in one pre-registered step, for example the learning rate. It would be gated the same way. Nothing was launched. `gradient_accumulation_steps` stayed at 16.

### 6. Deviations

- The B1 reference probe is B1 step 600's own seed-0 rows from its earlier `rtx-pro-6000` evaluation. All three seeds gave 11 of 16 boxed and 0 broken. It is not a new H200 run.
- The gate probes ran on HF `rtx-pro-6000`, the same hardware as that reference and as the final evaluations, not inside the H200 health job. Each export was copied to the bucket cloud to cloud and removed after its probe.
- The gate read the telemetry CSV, keyed by step, rather than the job log (the independent review's fix).
- The run directories are `grpo_b1_r1b_pilot-{control,flagship}`, because the launcher appends the arm.

### 7. Spend (Track A caps: $8.00 Modal, $2.00 HF)

- **Modal: $9.54 billed, over the $8.00 cap by $1.54.** Modal's hourly report, by app: training legs $6.75, four gate jobs $0.72, two final health checks $0.53, **six bucket copies $1.43**, verification, pins and alignment $0.12.
  - The overrun comes from the bucket copies. Each costs about $0.24 in a 64 GiB container, not the $0.05 I had assumed. The legs also ran longer than estimated.
  - The cap was not checked against the billing report between steps: a process gap to fix next time.
- **HF: $1.72**, under its cap. Four probes (309, 317, 310, 328 s) and two final evaluations (501, 485 s).

## 2026-12-05 — Prompt 19: uniform W3 g=32, cached student-trajectory distillation (OPD) against a matched continued-QAD control

### 1. Budget, reconciled and actual (Track B caps: $11.00 Modal, $5.50 HF)

| | Estimate | Actual |
|---|---:|---:|
| HF: W3 traces | ~$1.20 | $1.16 (1,513 s) |
| HF: OPD and control, 3 seeds each | ~$2.30 | $2.25 (2,974 s) |
| HF: Pilot A step 974 seeds 1 and 2 | ~$0.76 | $0.76 (990 s) |
| **HF total** | ~$4.25 | **$4.18** |
| Modal: OPD 500 steps | ~$3.40 | $3.63 |
| Modal: control 500 steps | ~$3.40 | $3.46 |
| Modal: two health checks, exports, pins, copies, snap digest | ~$0.90 | $1.07 |
| **Modal total** | ~$7.70 | **$8.16** |

Both tracks are under their caps. Modal figures are from its hourly billing report, by app; HF figures are from the jobs' own records at $2.75/h.

### 2. Code (commit `c9656580`, review fixes `a6f9fbea`)

**Fresh start from a checkpoint.** `train_qad.py` can now start fresh from a checkpoint of an exploratory run: new optimizer and schedule, set by `edgethink.start_checkpoint`, `start_snap_sha256` and `exploratory_quantizer`. It uses the guard Round-1 GRPO used, now shared in `launcher_common`:
- the start checkpoint's sidecar must record `pilot_a_w3_g32_act` and its step-0 reference snap `846965ed...8834`;
- the clip file must be `3dba1512...6bfd`;
- the live snap must equal the export's snap.

**Measured first, on CPU.** `export_w3_ptq.py --measure-only` on the Volume's `checkpoints/pilot_a_w3_g32_act_step974` gave `81a245f0...d162`. That is the value Prompt 16's export recorded, and it became the recipes' `start_snap_sha256`. The existing QAD recipes and the stock-start path are unchanged; a test checks that.

### 3. W3 student traces: truncation, rendering and selection-bias audit

**Requests.** 1,150 problems × 2 samples = 2,300 requests (`opd_traces.py requests`, seed 20261219), from the verified pool of 6,647 problems. The 53 held-out problems are left out, and 0 `dev_math` items. Sealed benchmarks were not read: the pool was deduplicated against them when it was built.

The draw is stratified by teacher verdict, keeping each verdict's pool share:

| | Correct | Incorrect | No training row |
|---|---:|---:|---:|
| Pool (6,647) | 3,094 | 2,301 (34.6%) | 1,252 |
| Drawn (1,150) | 535 | 398 (34.6%) | 217 |

Requests file `495e318d...ba99`.

**Generation** on HF `rtx-pro-6000` from the bucket's `checkpoints/pilot_a_w3_g32_act_step974`, job `6b1378885f905d9800586798`, 1,513 s. 2,300 of 2,300 answered, 0 failed, 9,147,865 tokens.

**Audit** (`opd_traces.py audit`). Each trace is graded as `dev_math` is graded. It is kept only if it finished, its turn is not empty, and its training row renders back to the sampled token ids under `gemma4_edgethink_train.jinja`.

| | Traces | Problems | Pass rate | Mean / median tokens | Teacher correct / incorrect / no row |
|---|---:|---:|---:|---:|---|
| Before | 2,300 | 1,150 | 38.9% | 3,977 / 3,436 | 46.5 / 34.6 / 18.9% |
| Dropped: cut inside an open thought | 316 | | | | |
| Dropped: does not render back | 110 | | | | |
| After the filter | 1,874 | 1,040 | **47.2%** | 3,245 / 2,889 | 49.3 / 34.0 / 16.7% |
| Drawn for the mix | 664 | 559 | 50.0% (332 / 332) | 3,338 / 2,993 | 48.5 / 33.0 / 18.5% |

**Selection bias, stated.** The filter removes long failures: cut traces are mostly wrong. That raises the pass rate by 8.3 points and shortens the kept traces by 18%. The stratified draw then fixes passed against failed at 50/50, and keeps the teacher-failed share near its pool value (33.0% against 34.6%).

Every kept trace renders back by construction, so there are 0 structural mismatches and 0 empty turns. The kept traces are `5064391d...fa70`.

### 4. Matched mixes and exposure (500 steps × 8 rows = 4,000 row draws)

| | OPD `opd_w3_g32_mix` | Control `qad_w3_g32_control_mix` |
|---|---:|---:|
| General rows (identical, checked by id) | 3,193 rows, 1,815,728 tokens | the same 3,193 rows |
| Math rows | 664 student traces, 2,216,708 tokens | 781 teacher rows, 2,217,782 tokens |
| Math token share | 54.97% | 54.98% |
| Rows / supervised tokens | 3,857 / 4,032,436 | 3,974 / 4,033,510 |
| Epochs in 500 steps | 1.037 | 1.007 |
| Test split | the 137 held-out rows of `mix_55_22_13_10_correct`, unchanged | the same |

The general block is 51.5% of each (category, thinking) cell of the source mix, taken by tokens. That keeps the thinking split exact: general QA 443,162 off against 444,759 on, instruction following 262,276 against 262,163.

The math gap is 1,074 tokens. Student tokens are the engine's sampled tokens; teacher tokens are the mix's supervised count, which may add a turn-end token per row.

Arrow files: OPD train `2ca098ca...6170`, control train `a8818a36...1acb01`, test `45e77b20...cab` (both mixes). On the Volume under `datasets/opd_w3_g32/`.

The two recipes differ only in `dataset` and `output_dir`, which a test checks: `opd_w3_g32_pilot_a974.yaml` and `qad_w3_g32_control_pilot_a974.yaml`. Shared settings: batch 4 × 2, `max_steps` 500, learning rate 4e-6 cosine with warmup 25, `adam_beta2` 0.999, clipping 1.0, BF16 optimizer, `max_length` 8,192, evaluation every 100 steps, save every 250, abort above held-out loss 0.20.

### 5. Training (Modal H200, fresh from Pilot A's pinned `checkpoint-974`)

| Held-out loss (137 rows) | Step 100 | 200 | 300 | 400 | 500 |
|---|---:|---:|---:|---:|---:|
| OPD | 0.1014 | 0.0995 | 0.0973 | 0.0958 | **0.0955** |
| Control | 0.1015 | 0.0986 | 0.0967 | 0.0955 | **0.0953** |
| Pilot A step 974 (its own end) | | | | | 0.0983 |

Container time: OPD 2,345 s, control 2,238 s. Neither run aborted. Pins `runs/{opd_w3_g32,qad_w3_g32_control}_pilot_a974/pinned/checkpoint-500` are both `PINNED_IDENTICAL`.

The OPD arm's training loss fell much further than control's: 0.035 against 0.079 on its last step. That is expected, since its math rows are the student's own tokens. Held-out loss on teacher text is the comparable number, and there the arms are within 0.0002.

| Health (`--reference` Pilot A 974) | Pilot A 974 | OPD 500 | Control 500 |
|---|---:|---:|---:|
| On the grid | 258/258 | 258/258 | 258/258 |
| Codes changed from 974 / from stock | 0 / 0.97% | 0.547% / 1.216% | 0.549% / 1.219% |
| Group absmax against 974 | 1 | 1.00012 | 1.00011 |
| KL(pT‖pQ) / KL(pT‖pM) / KL(pM‖pQ) | 0.0866 / 0.1475 / 0.2104 | 0.0845 / 0.1552 / 0.2180 | 0.0832 / 0.1529 / 0.2128 |

Exports: `checkpoints/opd_w3_g32_pilot_a974_step500` (`84ae35f7...a902`) and `checkpoints/qad_w3_g32_control_pilot_a974_step500` (`afdaa693...60ca`). Both bucket copies were removed after their evaluations; the bucket is back to 34.1 GB.

### 6. Three seeds each, four suites (`rtx-pro-6000`, frozen 710 prompts; seeds 0, +100,000, +200,000)

| | OPD 500, s0 / s1 / s2 | **mean ± SD** | Control 500, s0 / s1 / s2 | **mean ± SD** | Pilot A 974 (3 seeds) | B1 600 (3 seeds) | BF16 `rtx` |
|---|---|---:|---|---:|---:|---:|---:|
| `dev_math` strict | 44.0 / 42.0 / 42.7 | **42.9 ± 1.0** | 44.7 / 43.3 / 44.0 | **44.0 ± 0.7** | 42.0 ± 3.5 | 48.2 ± 1.9 | 54.7 |
| `dev_math` relaxed | 51.3 / 45.3 / 46.7 | 47.8 | 50.0 / 46.0 / 50.0 | 48.7 | 46.0 | 54.2 | 62.7 |
| A@1024 / 2048 / 4096 | | 5.1 / 17.3 / 31.1 | | 4.4 / 17.8 / 35.1 | 4.7 / 17.1 / 32.0 | 4.9 / 18.4 / 36.7 | 7.3 / 20.7 / 44.7 |
| Boxed format | 70.7 / 74.7 / 75.3 | 73.6 | 80.7 / 78.0 / 72.0 | 76.9 | 74.0 | 76.4 | 83.3 |
| Mean tokens: all / correct / incorrect | | 4,087 / 3,056 / 4,858 | | 3,818 / 2,801 / 4,616 | 4,079 / 2,948 / 4,912 | 3,836 / 2,935 / 4,670 | 3,231 / 2,757 / 3,803 |
| Tokens per correct, pooled over seeds | | 9,530 | | 8,678 | 9,713 | 7,955 | 5,911 |
| `dev_math` cut at the limit | | 14.0 | | 11.1 | 14.9 | 9.6 | 1.3 |
| IFEval: all (on / off) | 79.4 / 77.5 / 80.6 | **79.2 ± 1.6** (74.6 / 83.8) | 76.3 / 76.9 / 78.1 | **77.1 ± 1.0** (72.5 / 81.7) | 79.0 ± 1.9 | 78.3 ± 1.6 | 81.9 |
| MMLU-Pro non-math | 57.5 / 59.2 / 60.0 | **58.9 ± 1.3** | 57.9 / 53.8 / 56.7 | **56.1 ± 2.1** | 52.9 ± 2.1 | 61.8 ± 2.0 | 68.3 |
| MMLU-Pro STEM / letter format | | 57.7 / 96.4 | | 54.2 / 95.6 | 48.2 / 96.7 | 59.5 / 98.5 | 67.9 / 99.2 |
| BFCL: all (call / irrelevance) | 83.8 / 83.8 / 80.6 | **82.7 ± 1.8** (80.3 / 90.0) | 83.1 / 81.9 / 80.6 | **81.9 ± 1.3** (79.4 / 89.2) | 84.4 ± 2.7 | 80.8 ± 2.6 | 82.5 |
| Thought opened twice (of 2,130 per arm) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Paired problem-level 95% bootstrap, 10,000 draws, every model's seeds nested in each problem. Tokens per correct answer uses the ratio bootstrap. The intervals cover inference seeds; there is one training seed per arm, so they say nothing about training-seed reproducibility.

| Minus | `dev_math` | IFEval | MMLU-Pro | BFCL | Tokens per correct |
|---|---|---|---|---|---|
| **OPD − control** | −1.1 (−6.2, +4.0) | +2.1 (−1.5, +5.6) | +2.8 (−0.8, +6.5) | +0.8 (−1.5, +3.1) | +9.8% (−4.6, +26.4) |
| OPD − Pilot A 974 | +0.9 (−3.3, +4.9) | +0.2 (−3.3, +3.8) | **+6.0 (+2.5, +9.6)** | −1.7 (−4.0, +0.4) | −1.9% (−11.8, +9.6) |
| Control − Pilot A 974 | +2.0 (−2.2, +6.2) | −1.9 (−5.0, +1.2) | +3.2 (−0.6, +6.9) | **−2.5 (−4.8, −0.6)** | **−10.7% (−20.1, −0.2)** |
| OPD − BF16 `rtx` | **−11.8 (−19.1, −4.4)** | −2.7 (−7.7, +2.5) | **−9.4 (−14.3, −4.6)** | +0.2 (−4.0, +4.6) | **+61.2% (+36.1, +90.4)** |
| OPD − B1 600 | **−5.3 (−9.8, −0.9)** | +0.8 (−3.5, +5.0) | −2.9 (−6.7, +0.8) | +1.9 (−0.6, +4.2) | **+19.8% (+6.9, +35.0)** |
| Control − B1 600 | −4.2 (−9.3, +0.7) | −1.2 (−5.2, +2.7) | **−5.7 (−9.4, −1.8)** | +1.0 (−1.0, +3.3) | +9.1% (−3.9, +24.4) |

### 7. Verdict on uniform W3 g=32 recovery

**Cached student-trajectory distillation shows no detectable advantage over matched teacher replay**, on any suite. The largest gap is MMLU-Pro, +2.8 (−0.8, +6.5): suggestive, inside noise.

Continued distillation from step 974 helps MMLU-Pro in both arms. OPD gains +6.0 (+2.5, +9.6), significant. Control gains +3.2 (−0.6, +6.9), which is not significant, but it does buy 10.7% fewer tokens per correct answer.

Neither arm recovers uniform W3. OPD ends at 58.9% on MMLU-Pro, still under the 60% rollout floor and 2.9 points under B1. On `dev_math` it is 5.3 points under B1 (significant), and its tokens per correct answer are 19.8% above B1's.

B1's mixed grid stays the better base. Uniform W3 g=32 remains a research branch: a larger OPD round is not justified by these numbers. If tried, it should test the MMLU-Pro hint with more training seeds before spending on a longer run.

### 8. Deviations

- Each mix is matched on math tokens, not rows. That leaves OPD at 1.037 epochs and control at 1.007 in 500 steps (3,857 against 3,974 rows).
- `abort_above_eval_loss` is a command-line flag of `train_qad.py`, passed identically to both arms, not a recipe key.

### Verification and commits (Prompts 18b and 19)

- **Commits:** `c9656580` (Stage 1 code for both tracks), `a6f9fbea` (the independent review's bookkeeping fixes), and these entries in the commit after them. Pushed to `origin/work`.
- **Files changed:** `scripts/edgethink/grpo_pilot.py`, `grpo_telemetry.py`, `opd_traces.py` (new); `train_grpo.py`, `train_qad.py`, `launcher_common.py`, `modal_train_eval.py`, `export_w3_ptq.py`, `quantization/fixed_clip.py`; the recipes `grpo_path_b_b1_step600_pilot18b.yaml`, `opd_w3_g32_pilot_a974.yaml` and `qad_w3_g32_control_pilot_a974.yaml`; the tests `test_grpo_pilot18b.py` and `test_opd_w3_pilot19.py` (new), `test_training_launchers.py` and `test_modal_train_eval.py`; `docs/RUN_LOG.md`.
- **Independent review** of `c9656580` before the GPU jobs: nothing blocking. Its four bookkeeping findings were fixed in `a6f9fbea`; the fifth, `resume_from_checkpoint: true` refused on a start-checkpoint run, matters only for a manual run.
- **Tests:** `python -m pytest tests/edgethink/ -v`, run in two halves for the workstation's memory (`logs/latest.log`): **742 passed, 2 skipped**. `python scripts/edgethink/gate12_probe.py check-env`: 13 pass, 1 fail (`whitehalo_1_3_0`, as on every workstation run), 1 skip.
- **Queues:** `modal container list` and `hf jobs ps` are empty.

## 2026-12-05 — Prompt 20a (2026-12-05, unattended)

Program A efficiency preparation and bounded deployment checks. No full training was launched. Code: commits
`b74176ea` (the vLLM client sends a request's `logit_bias`), `6085c393` (20a tooling), `9b4a1eb3` (Modal jobs).

### Result in short

- **A1 done.** On B1's Round-1 rollouts, the verifier-selected oracle reaches pass@8 0.761 against a sampled pass@1
  of 0.480. The shortest correct rollout per problem averages 2,575 tokens, against 3,154 for a random correct one
  (−18%). Two matched SFT mixes are built on the same 1,419 problems and the same 3,193 replay rows. Halo's own
  preprocessing confirms their sizes in the Halo image.
- **A2 blocked at the paid stage.** There are no Baseten credentials, no Model API credit information, and no
  public-release terms on the workstation. $0 was spent. The deterministic stages ran: the strata, 150 candidates,
  the **30-trace review pack** `logs/20a/ecn_manual_audit_30.md` and 938 correct-vs-correct SMPO pairs. No ECN is
  verified, so no ECN dataset was built.
- **A3 passed, with one finding.** Halo's SFT and SMPO trainers both run from B1's pinned checkpoint-600: 258/258
  layers, finite nonzero gradients, save, reload and export parity, peak 48.6 GB (SFT) and 73.1 GB (SMPO) on an
  H200. The softcap is applied exactly once. **Finding:** Halo's completion-only collator also supervises the
  3-token assistant header `<|turn>model\n`.
- **A4 inconclusive.** A `−2.0` logit bias on ten self-doubt tokens cuts their frequency to about a quarter. The
  effect on accuracy and length is small and inconsistent across BF16, B1 and Pilot A (64 problems, one seed).
- **A5 diagnosed, not fixed.** Prompt 16's INT3 load failure is a packing-layout disagreement between unmodified
  vLLM 0.32 (dense 3-bit bitstream) and compressed-tensors 0.17 (ten codes per int32). Humming itself accepts 3-bit
  weights. Quantized per-layer embeddings (35% of the model) have a code path in vLLM 0.32, untested on a GPU.

### A1: oracle frontier and matched SFT mixes (`oracle_frontier.json`, `dataset_provenance.json`, `dataset_check.json`)

Source: `grpo_round1_b1_step600_notrunc` (1,865 problems, 14,920 rollouts; hashes verified on read). A rollout is
"usable" when it is strict-correct, in valid format and not truncated.

- **Usable rollouts:** 1,419 problems have at least one and 1,264 have two or more distinct ones.
- **Length spread:** within a problem, correct lengths spread by 512+ tokens in 938 problems and by 1,024+ in 680.

| Lengths (tokens) | Mean | Median | p10 | p90 | ≤2,048 | ≤4,096 |
|---|---:|---:|---:|---:|---:|---:|
| All rollouts | 3,530 | 2,988 | 905 | 7,619 | 32.3% | 66.3% |
| `random_correct` | 3,154 | 2,784 | 937 | 5,910 | 33.6% | 71.2% |
| `shortest_natural` | 2,575 | 2,293 | 780 | 4,890 | 43.8% | 83.4% |

**Verifier-selected oracle bounds, not deployable pass@1:**
- pass@8 is 0.761; A@512 / A@1024 / A@2048 / A@4096 are 0.031 / 0.125 / 0.334 / 0.634.
- pass@8 by teacher verdict: 0.964 where the teacher was correct, 0.444 where it was incorrect, 0.815 for
  `no_training_row`.
- Unverified deterministic screening: 2,126 of the 7,762 failed or truncated rollouts mention the gold answer in
  their first half. 1,037 of those golds are two characters or fewer, so many matches are coincidental.

**Mixes** (`datasets/sft_efficiency_20a/` on the Volume, 24 MB and 22 MB). Both cover the same 1,419 problems and
share Prompt 19's exact 3,193 replay rows and the 137-row test split. After **Halo's own SFT preprocessing**:

| | Arm A `random_correct_sft` | Arm B `shortest_natural_sft` |
|---|---:|---:|
| Rows in / dropped at 8,192 / dropped at 9,216 | 4,612 / 5 / 0 | 4,612 / 2 / 0 |
| Supervised tokens (at 8,192) | 6,262,291 | 5,464,704 |
| Math / general share | 70.9% / 29.1% | 66.6% / 33.4% |
| Thinking on / off share | 88.7% / 11.3% | 87.0% / 13.0% |
| Rows with zero supervised tokens | 0 | 0 |

- **Loss normalization (from the trainer in the image):** a token mean per micro-batch, divided by
  `gradient_accumulation_steps`. This contradicts the step-level reading of the local code. At 8 rows a step, 500
  steps are 0.87 epochs for both arms.
- **Exposure difference, disclosed:** at equal steps Arm B sees about 13% fewer supervised tokens, and its math
  share is lower (66.6% against 70.9%).

### A2: ECN pilot (`ecn_pilot_report.json`, `ecn_candidates_150.jsonl`, `ecn_manual_audit_30.md`)

- **Preflight: blocked.** No Baseten key, config or SDK was found, so credit, pricing and release terms could not be
  confirmed. No request was sent, $0.
- **Stage 1 strata** (unverified deterministic screening; a rollout can fall in several):

| Stratum | Count |
|---|---:|
| (a) long correct, early mention or hesitation | 3,240 |
| (b) failed, early mention then reconsidered | 1,411 |
| (c) incorrect with a numeric gold match (stress cases) | 2,312 |
| (d) concise correct | 1,906 |
| (e) hard problem, long correct | 329 |

- **150 candidates:** 30 per stratum, seed 20261220, each with a *deterministic candidate cut, not a verified ECN*.
- **Review pack:** 30 traces (6 per stratum) for your review before any scaling. No auditor ran, so precision and
  the false-positive rate are not measured.
- **SMPO pairs:** 938 correct-vs-correct pairs (shortest chosen, longest rejected, gap ≥512 tokens; median gap 1,155
  tokens).
- **Not built:** the `ecn_pruned_sft` and `rescued_abandoned_correct` prototypes, since no ECN is verified.
- **Proposal:** fix the cut rule from your review of the pack. Then run one capped auditor pass over the 4,651 (a)+(b)
  traces, about 22.4M input and 1.4M output tokens, once pricing is confirmed. No repeated tiny pilot.

### A3: Halo SFT and SMPO compatibility (`trainer_compat_report.json`, Modal H200, 22-min cap)

Two subprocesses, each loading B1 pinned checkpoint-600 on its own. The live snap equals `33ed86c4...d96f` in both.

| | SFT (`DistributedSFTTrainer`) | SMPO (`SMPOTrainer`, `chosen_sft_ratio: 1.0`) |
|---|---|---|
| Wrapped / gradients finite and nonzero | 258 / 258 | 258 / 258 |
| Near-8k example trained | yes (8,116-token row) | yes (near-8k pair) |
| Step time | 9.8 s, then 0.7 s | 6.3 s, then 2.9 s |
| Peak VRAM (reserved) | 48.6 GB | 73.1 GB |
| Save → reload → export | 258/258 on the grid, snaps equal | 258/258 on the grid, snaps equal |

**Softcap parity gate, first batch (8,041 supervised tokens):**
- Trainer loss 0.168551 against a manual fp32 CE with `30·tanh(z/30)` applied once.
- Mismatch: 1.3e-8 in native dtype; 0.269 for no cap; 0.091 for a double cap. The softcap is neither omitted nor
  applied twice.

**SMPO preflight passed:** prefix invariant, no newline injected before `<channel|>`, no empty reply, and the
9,216 / 1,024 / 8,192 budget holds.

**`chosen_sft_ratio: 1.0` proof** (tests on Halo's own loss, extracted from its source):
- The rejected NLL adds exactly 0.0 gradient.
- An active margin still moves the rejected side; an inactive one leaves it at exactly zero.
- Halo's margin loss is `smooth_lower_bound`, not the `relu(...)²` form written in the prompt; the tests check what
  Halo implements.

**Finding: the assistant header is supervised.** Halo's `DataCollatorForCompletionOnlyLM` starts the supervised span
at `<|turn>` of `<|turn>model\n`, not after it. Thought, `<channel|>`, answer and `<turn|>` are supervised as
intended.
- Effect: three extra supervised tokens per turn, teaching the model to emit the header after a user turn.
- This is harmless to content, but it should be decided before Prompt 21: accept it, or change the response
  template.
- The structural check flags 100% of rows for this one reason only.

Preflight design slip, not a Halo fault: the "between 8,192 and 9,216" synthetic row came out at 9,243 tokens. So
Halo dropping it at 9,216 is correct, and the over-length check still needs a row strictly between the two lengths.
`use_liger_kernel` was false in both runs; the `true` path was not run.

### A4: hesitation diagnostic (`commitment_hesitation_diagnostic.json`, `diagnostic_audit_pack.md`)

- **Cohort and runs:** 64 training-only problems: 30 teacher-correct, 22 incorrect, 12 no-row, stratified by B1
  pass count. No `dev_math` or sealed item was read.
- **Penalty:** `logit_bias −2.0` on 10 single-token triggers: `Wait`, ` Wait`, `wait`, ` wait`, `Alternatively`,
  ` Alternatively`, `Hold`, ` Hold`, `Hmm`, ` Hmm`. `\nWait` is skipped, because biasing it would mean biasing the
  newline token.
- **Jobs:** three `rtx-pro-6000` jobs, 1,040 s in all.

| Model, natural → penalized | Strict accuracy | Tokens per correct | Valid format | Cut | Triggers / 1k tokens |
|---|---|---|---|---|---|
| BF16 | 56.2 → 53.1% | 5,503 → 5,738 | 84.4 → 79.7% | 1.6 → 3.1% | 0.41 → 0.13 |
| B1 step 600 | 50.0 → 51.6% | 7,042 → 6,592 | 78.1 → 81.2% | 10.9 → 10.9% | 0.60 → 0.15 |
| Pilot A step 974 | 46.9 → 42.2% | 7,935 → 8,922 | 78.1 → 76.6% | 12.5 → 9.4% | 0.67 → 0.18 |

- **Reading:** the bias works mechanically, but its effects are within one-seed noise at n=64. They are not
  consistent in sign across models: B1 is slightly better, Pilot A slightly worse.
- **No collapse or stutter** in any of the 384 completions.
- **Audit:** the 36-trace stratified pack is ready for review. No auditor ran (Baseten blocked), so no failure class
  is claimed.
- **Scope:** this is a checkpoint-level behavioral comparison, not a causal test of quantization. It is an
  inference-time effect, not a training claim. It does not block shortest-correct SFT.

### A5: deployment checks (`ple_tensor_inventory.json`, `deployment_feasibility.json`, `vllm_inspect.log`)

**Inventory**, from the safetensors header (7,996,157,418 BF16 params, 15.99 GB on disk; `lm_head` tied):

| Group | Params | Bytes on disk |
|---|---:|---:|
| MLP projections | 3.30B | 6.61 GB |
| **Per-layer embeddings** (`embed_tokens_per_layer`, [262144, 10752]) | 2.82B | 5.64 GB |
| `embed_tokens` | 0.67B | 1.34 GB |
| Attention projections | 0.64B | 1.28 GB |
| Audio tower | 0.31B | 0.62 GB |
| Vision tower | 0.17B | 0.34 GB |

Estimated resident memory in BF16 matches the file size, an estimate.

**INT3 in unmodified vLLM 0.32** (CPU inspection of the pinned image):
- Cause: `CompressedTensorsWNA16` allocates `ceil(in·3/32)` int32 words (240 for in=2560), while compressed-tensors
  0.17 writes ten codes per word (256). That is exactly Prompt 16's `load_merged_column_weight` assertion.
- The 4-bit widths agree, which is why W4 loads.
- `HummingLinearKernel.can_implement` does not refuse 3 bits.
- An exporter-side dense-bitstream packer is a plausible fix, but whether Humming decodes that layout correctly is
  unverified. No GPU job was run ($0 of the $1.00 sub-cap) and no kernel written. Marlin is untouched.

**Embeddings:**
- vLLM 0.32's compressed-tensors config dispatches a scheme for real embedding lookups, and gemma4 builds
  `embed_tokens_per_layer` with `quant_config`.
- Which schemes it supports, and whether resident memory actually drops, need a GPU load test.
- Compliance rules from `AGENTS.md` and `submission.yaml` are recorded in the JSON. Nothing was installed or patched.

### Spend against the caps (20a)

| | Cap | Spent |
|---|---:|---:|
| Modal | $3.00 | about $0.56 (smoke $0.54, dataset check $0.02; billing report, by app) |
| HF Jobs | $3.50 | about $0.79 (A4: 1,040 GPU-s) plus a few cents for the CPU-basic A5 inspection |
| Baseten | $5.00 | $0 (blocked) |

### Open questions for the morning

1. **Header supervision:** accept that Halo supervises `<|turn>model\n`, or fix the response template before
   Prompt 21?
2. **Baseten:** provide credentials and confirm credit and release terms if the ECN auditor should run.
3. **Review pack:** read the 30-trace pack before any ECN scaling.

### Prompt 21 proposal

Two matched SFT arms from B1 pinned checkpoint-600, with the same replay and recipe and only the math rows
differing. One training seed each; three evaluation seeds each.
- **Arm A `random_correct_sft`.**
- **Arm B `shortest_natural_sft`.**

Run the same steps (e.g. 500 at 8 rows a step, 0.87 epochs) and disclose Arm B's 13% fewer supervised tokens, or add
a token-matched variant of B if budget allows. Use the correct-vs-correct SMPO pairs only as a later, separate arm
(the smoke run fits in 73 GB). Do not repeat a tiny ECN pilot.

## 2026-12-05 — Prompt 20b (2026-12-05, unattended)

Uniform-W3 representation screen and projection-only B1 interpolation. No training. Code: `d29a1d38`, jobs `9b4a1eb3`.

### Result in short
- **The representation matters more than expected.** An 8-level asymmetric INT3 grid (affine, 3-bit integer zero
  point, iterated ACT-weighted scale and offset) roughly halves full-vocabulary KL to the teacher against the 7-level
  symmetric reference. In single-seed behavior, B1-600 quantized straight to uniform W3 g32 this way (5c), with no
  training, matches 974 steps of trained Pilot A on `dev_math` and beats it on MMLU-Pro. Cost: **3.594 bpw**, not
  3.500, and physical packing is unverified.
- **Projection-only interpolation adds nothing.** Every α lands between B1-300 and B1-600 on teacher KL, so it was
  not served.
- **Cleanup is done.** `tmp_20b/` is deleted, the bucket is at 34.34 GB, and no job or container is left running.

### Stage 0 (Modal CPU, `logs/20b/stage0_prep.json`)
- **Non-target tensors:** 1,818 of the 1,872 are byte-identical across B1-300, B1-600 and stock. The other 54 are the
  k/v projections and k_norm of the KV-sharing layers 24–41: stock holds them and the checkpoints don't store them.
- **Optimizer state:** `optimizer.pt` (15.6 GB) holds BF16 `exp_avg` and `exp_avg_sq` for exactly the 258 wrapped
  linears, at step 600. That is Adam's running second moment, not a verified Fisher estimate.
- **Staging:** both masters were staged cloud to cloud, with SHA-256 equal to the pins (600 `533a361a...914d`,
  300 `e875d78a...8095`).

### Stage 1 (HF `edgethink-20b-rep-screen`, 1,110 s; `stage1_representation_screen.json`, `stage1_table.md`)
| Candidate | Rel. ACT-weighted sq. error | Packed bpw | KL(pT‖pQ) | KL(pM‖pQ) | Top-1 = teacher |
|---|---:|---:|---:|---:|---:|
| 0: stock → 7-level ACT (reference) | 0.0402 | 3.500 | 0.2157 | 0.2157 | 0.882 |
| 1a: 8-level signed | 0.0334 | 3.500 | | | |
| 1b: 8-level affine, int3 ZP | 0.0254 | 3.594 | | | |
| 1c: 8-level affine, bf16 offset | 0.0204 | 4.000 | | | |
| 2a / 2b: iterated scale, 7- / 8-level | 0.0350 / 0.0288 | 3.500 | | | |
| **2c: 8-level affine, iterated (a*, z*)** | 0.0223 | 3.594 | **0.1221** | 0.1221 | 0.912 |
| 3: intra-MLP smoothing (no gain) | 0.0402 | 3.500 | | | |
| 4: 2c + smoothing | 0.0223 | 3.594 | 0.1225 | 0.1225 | 0.912 |
| 5a / 5b: B1-600 → 7-level, stock / B1 moments | 0.0403 | 3.500 | 0.1647 / 0.1652 | 0.1868 / 0.1865 | 0.898 / 0.897 |
| **5c: B1-600 → 2c + smoothing, B1 moments** | 0.0224 | 3.594 | **0.1033** | 0.1095 | 0.918 |
| 6: projection-only interpolation, α 0.3 / 0.5 / 0.7 | 0.0240 | B1 grid | 0.0618 / 0.0605 / 0.0594 | 0.0884 | 0.937–0.939 |
| B1-600 / B1-300 on their own grid | 0.0240 | B1 grid | 0.0591 / 0.0637 | 0.0887 / 0.0885 | 0.939 / 0.936 |

**Notes on the candidates:**
- Smoothing passed its FP32 and BF16 equivalence gates, with transformed `down` moments, but gave no reconstruction
  gain.
- The stock and B1-conditioned moments give near-identical results (5a against 5b).
- Every candidate is a simulated BF16 snap; no physical packing is claimed.

### Stage 2 (HF `edgethink-20b-behav-screen`, 940 s; snapped BF16 behavioral evaluation, simulated grid)
| Seed 0, rtx-pro-6000 | `dev_math` | Boxed | A@2048 | Tokens/correct | MMLU-Pro | STEM |
|---|---:|---:|---:|---:|---:|---:|
| **5c** B1-600 → W3 affine (3.594 bpw) | 46.0% | 77.3% | 16.7% | 8,210 | **58.8%** | 55.4% |
| **2c** stock → W3 affine (3.594 bpw) | 38.7% | 70.7% | 20.0% | 10,237 | 56.2% | 57.1% |
| Stock W3 g32 ACT PTQ (Pilot A step 0) | 15.3% | | | | 50.8% | |
| Pilot A step 974 | 46.0% | 75.3% | 17.3% | 9,248 | 52.9% | 53.6% |
| W3 OPD 500 | 44.0% | 70.7% | 15.3% | 9,479 | 57.5% | 55.4% |
| B1 step 300 / 600 | 42.7 / 49.3% | 74.0 / 79.3% | 15.3 / 18.7% | 8,677 / 7,738 | 65.4 / 62.5% | 67.9 / 62.5% |
| BF16 `rtx` | 54.7% | 83.3% | 20.7% | 5,911 | 68.3% | 67.9% |

No completion collapsed. Each figure is one seed, so differences of a few points are within seed noise (B1's 3-seed
SD is about 2 points).

### Packing and runtime honesty
- **Numerical representation:** 8-level codes {0..7} with a per-group integer zero point.
- **Theoretical packed bpw:** 3.594 (3-bit codes, a BF16 scale and a 3-bit zero point per 32 weights).
- **Physical storage:** not verified (simulated BF16 snap).
- **Runtime:** unmodified vLLM 0.32 / compressed-tensors 0.17 already refuse dense 3-bit loading (Prompt 20a's A5
  shows the 240-against-256 packing mismatch). An asymmetric 3-bit grid needs the same dense-bitstream fix plus
  zero-point support, which is unverified.

### Spend against the caps (20b)
- **Modal $0.30 of $1.50:** two bucket copies at $0.27 and $0.02 (the second was deduplicated), plus the CPU prep
  at $0.015. From the billing report, by app.
- **HF about $1.6 of $4.50:** Stage 1 about 1,150 s and Stage 2 about 1,000 s, startup included, at $2.75/h.

### Go/No-Go for Prompt 22
- **(a) Go: initialize uniform-W3 recovery from 5c** (B1-600 masters on the 8-level affine grid with iterated
  weighted scale and offset, B1 moments; drop smoothing, which added nothing). Two conditions first: accept 3.594
  bpw, or test the 8-level signed grid at 3.500 (1a/2b) as the strict-budget variant; and confirm on 3 seeds.
  Deployment needs the dense INT3 packer work regardless.
- **(b) No-Go on projection-only interpolation:** it never beats B1-600, so it doesn't warrant 3-seed confirmation.

### Verification (Prompts 20a and 20b, one session)

- **Tests:** `python -m pytest tests/edgethink/ -v`, run in two halves for the workstation's memory (`logs/20a/pytest.log`): **844 passed, 2 skipped**.
- **check-env:** 13 pass, 1 fail, 1 skip. The fail is the workstation-only `whitehalo_1_3_0`; the cloud images `hopper-1.3.0` and `vllm-0.32.0-1.3.0` are pinned.
- **Queues:** `modal container list` and `hf jobs ps` are empty.
- **Overnight Modal:** $0.86 by the billing report (20a $0.56, 20b $0.30), within the $4.50 ceiling.
- **Overnight HF:** about $2.4 (20a about $0.8, 20b about $1.6), within $8.00.
- **Baseten:** $0, blocked by missing credentials.
- **Commits:** `b74176ea`, `6085c393`, `d29a1d38`, `9b4a1eb3`, and this entry.
- **Deviations:**
  - The jobs went into the shared `modal_train_eval.py` (single session, one editor).
  - A4 ran as three per-model jobs (`edgethink-vllm-20a_diag_*`, 15-minute caps each) instead of one combined job.
  - A5 ran no GPU job.

---

## 2026-12-05 — Prompt 21A & Prompt 21B Phase B1 (Unattended Overnight Session)

### Step 0: Preflight & Trajectory Preservation
- Started on `work` at `HEAD = e32767df`; verified competition setup (`origin = johannn05/halo-private` private, `halo = whitecircle/halo`, `base_commit = e4048dd7cbbfbc71dacf58281fa0f9063675af9f`).
- Verified live Antigravity transcripts on disk and logged paths (zero secrets) to `logs/21_handoff/neon_trajectory_manifest.json`.
- Recorded starting Modal billing snapshot in `logs/21_handoff/starting_modal_billing.json`.

### Prompt 21B Phase B1 — Three-Seed Confirmation of Asymmetric Uniform-W3 (`5c`) (No Training)
- **Code & tests:** `scripts/edgethink/w3_asym_confirm_21b1.py`, `tests/edgethink/test_prompt21b1_confirm.py` (`28349031`, anchor path fix `943d3d98`). Full writeup in `logs/21b1/SUMMARY.md`.
- **Artifact & hash gate:** Staged `runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600` (`model.safetensors` SHA-256 `533a361a...914d`) to `tmp_21b1/b1_step600_master` (`ap-y0mc2JmnqXKroAmy4xwNOA`, $0.03 Modal). Reused B1 activation moments (`1cf0ee86...3f19a`). Reconstructed `5c` (`affine8_int3_iter`, `g=32`, smoothing on) verified `served_decoder_linear_sha256 == stored_snap_sha256 == 04cf081055fda1ecc587c951f825ec31b7857d69e6e32a14f7e6039d96f83ee5` (`258/258` on grid) before serving.
- **Honest precision accounting:** `5c` / `5c_nosmooth` = `3.000 bpw` codes, `3.59375 bpw` nominal packed (`g=32`, BF16 scale + 3-bit ZP), `16 bpw` simulated BF16 snap (physical packing unverified); `5d_signed8` (`{-4..3}`, no ZP) = `3.50000 bpw` nominal packed. Starting checkpoint is B1-600 (600-step QAD-recovered), not stock PTQ.
- **KL ablation (`probe_rows.jsonl`, 52,021 tokens, full-vocab FP32 KL; B1-600 unsnapped master `0.0422`):**
  - `5c` (3.59375 bpw, smooth on): `KL(pT‖pQ) = 0.1033`, `KL(pM_B1‖pQ) = 0.1095`, top-1 `0.9184`.
  - `5c_nosmooth` (3.59375 bpw, smooth off, SHA `94f76a88...096b`): `KL(pT‖pQ) = 0.1034`, `KL(pM_B1‖pQ) = 0.1095`, top-1 `0.9188` — smoothing adds zero benefit; drop it in Phase B2.
  - `5d_signed8` (3.50000 bpw, no ZP, SHA `b6bfa107...d58f`): `KL(pT‖pQ) = 0.1309`, `KL(pM_B1‖pQ) = 0.1420`, top-1 `0.9092` (+26.6% teacher KL vs `5c_nosmooth`, still well ahead of `sym7` `5b`'s `0.1652`).
- **3-seed behavioral results (`edgethink-21b1-confirm`, HF job `6b13e28b5f905d98005a327a`, `rtx-pro-6000`, `1,176 s`, `$0.898`, `0` failed requests, `artifacts/confirm_21b1/seed{0,1,2}`):**
  - `dev_math` strict: **40.9 ± 3.1%** (`42.7%`, `42.7%`, `37.3%`) | relaxed: **44.9 ± 4.3%** | boxed: **78.2 ± 2.7%** | `A@1024/2048/4096`: **5.6 / 16.2 / 34.2%** | mean tok: **3,853 ± 47** | pooled `tokens/correct`: **9,423** | trunc: **9.8%**.
  - `IFEval`: **77.3 ± 1.6%** (`72.5%` on / `82.1%` off) | `MMLU-Pro`: **59.4 ± 2.1%** (`STEM 53.6%`, letter `98.2%`) | `BFCL`: **88.1 ± 0.6%** (`85.8%` call / `95.0%` irrel).
  - **0 stutters, 0 collapsed, 0 duplicate `<|turn>model\n` headers** across `2,130` completions.
  - Paired 10k-resample 95% CIs (`5c` minus anchor): vs `Pilot A 974` (`dev_math −1.1 pp [−5.6, +3.1]`, `MMLU +6.5 pp [+2.5, +10.6]`, `BFCL +3.8 pp [+0.2, +7.3]`); vs `W3 OPD 500` (`dev_math −2.0 pp [−7.1, +2.9]`, `tpc −108 [−1,427, +1,281]`, `MMLU +0.6 pp`, `BFCL +5.4 pp [+2.5, +8.3]`); vs `B1-600` (`dev_math −7.3 pp [−12.9, −2.0]`, `BFCL +7.3 pp [+3.8, +10.8]`).
- **Cleanup & Go/No-Go:** `/tmp/confirm_21b1/5c` deleted in job `finally`; `tmp_21b1/b1_step600_master/` deleted from HF bucket (`0` files left; `logs/21b1/cleanup_manifest.json`). **GO to Phase B2** using `5c_nosmooth` (no training launched tonight).

### Prompt 21A — Matched Random-Correct vs. Shortest-Natural SFT on Pilot B1
- **Code, recipes & tests:** `configs/edgethink/recipes/sft_b1_21a_{random_correct,shortest_natural}.yaml` (differ only in `dataset` and `output_dir`), `scripts/edgethink/{modal_sft_21a,sft_21a_gate_and_score}.py`, `--abort-if-eval-loss-jump-above` in `train_sft.py` / `launcher_common.py`, `tests/edgethink/test_prompt21a_sft.py` (`bf2573f2`, `eca488b3`). Full writeup in `logs/21a/SUMMARY.md`.
- **Precheck & locked schedule:** `vram-precheck` (`ap-moc2VdhfuYb5xwUhxvaNZN`, `110.7 s`) verified over-length drop strictly in `(8192, 9216)` and longest-row `bs=2` peak reserved `90.98 GB << 125.0 GB` (`258/258` finite nonzero grads). Both arms ran `max_length: 9216` (`0` dropped), `bs=2, grad_accum=4, eval_bs=2`, `max_steps: 350` (`0.6071` epochs), `lr: 2.5e-6`, cosine (`warmup 18`), `eval_steps: 50`, `save_steps: 175`, `abort-jump 0.25`, starting from `B1 pinned/checkpoint-600` (`33ed86c4...d96f`). Loss normalization: token mean per micro-batch divided by `gradient_accumulation_steps` (`DataCollatorForCompletionOnlyLM`, `include_marker=True`).
- **Training, exposure & checkpoint health:**
  - **Arm A (`random_correct_sft`):** `ap-9sH0K1...` (0→175 + gate175, `1,003 s`, `$1.5556`) & `ap-DOcTfE...` (175→350, `978 s`, `$1.5209`). Consumed **`3,856,881`** unmasked output tokens (`1,751.9 s` trainer GPU). Held-out `eval_loss`: `0.4360 → 0.3898 (175) → 0.3865 (350)`. Pinned `checkpoint-350` SHA `162f4d40...dc3c` (`PINNED_IDENTICAL`); export SHA `9227b8a3...fb936` (`snapped_decoder_linear_sha256` `49c34b88...45ce`, `258/258` on grid); `0.579%` code flips from B1-600; snapped `KL(pT‖pQ) = 0.0648` (`top1 93.75%`), `KL(pM‖pQ) = 0.0949`.
  - **Arm B (`shortest_natural_sft`):** `ap-ehiGwz...` (0→175 + gate175, `972 s`, `$1.5104`) & `ap-oDmJwp...` (175→350, `875 s`, `$1.3631`). Consumed **`3,315,537`** unmasked output tokens (`−14.04%` vs Arm A; higher general replay share `33.3%` vs `28.9%`; `1,609.3 s` trainer GPU). Held-out `eval_loss`: `0.4360 → 0.3906 (175) → 0.3873 (350)`. Pinned `checkpoint-350` SHA `6d288887...eea5` (`PINNED_IDENTICAL`); export SHA `17636f67...cd048` (`snapped_decoder_linear_sha256` `8a09f230...bbdd`, `258/258` on grid); `0.583%` code flips from B1-600; snapped `KL(pT‖pQ) = 0.0650` (`top1 93.69%`), `KL(pM‖pQ) = 0.0951`.
  - Combined `pin-and-health`: `ap-O81dOuP7oLeRltvyiuOeF2` (`702 s`, `$1.0936`). Bucket copies: `ap-AW6RHo...` (`$0.2434`), `ap-sznabQ...` (`$0.2444`).
- **Full 3-seed HF `rtx-pro-6000` evaluation (6 jobs, `0` failed requests, `logs/21a/scores_21a_final.json`):**

| Model (3-seed mean ± SD) | `dev_math` strict | relaxed | Boxed | `A@1024 / 2048 / 4096` | Mean tok (ok) | Pooled `tok/correct` | Trunc | `IFEval` | `MMLU-Pro` (STEM) | `BFCL` | Stut / Col / DupHdr |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---|
| `BF16 rtx` *(1s ref)* | 54.7% | 62.7% | 83.3% | 7.3 / 20.7 / 44.7% | 3,231 | 5,911 | 1.3% | 81.9% | 68.3% (67.9%) | 82.5% | 0 / 0 / 0 |
| `B1 step 600` (3s) | 48.2% | 54.2% | 76.4% | 4.9 / 18.4 / 36.7% | 3,836 | 7,955 | 9.6% | 78.3% | 61.8% (59.5%) | 80.8% | 0 / 0 / 0 |
| **Arm A (`random_correct`)** | **54.2 ± 6.3%** | **55.3 ± 5.9%** | 88.0% | 6.7 / **22.0** / 40.9% | 3,775 (2,853) | **6,962** | 10.0% | **82.3%** | **63.3%** (66.1%) | **88.8%** | 2 / 0 / 13 |
| **Arm B (`shortest_natural`)** | **52.7 ± 1.3%** | 53.6 ± 1.7% | **90.7%** | **7.3 / 22.9 / 42.9%** | **3,613** (2,621) | **6,861** | **8.0%** | **82.7%** | **63.1%** (64.9%) | **87.1%** | 1 / 0 / 15 |

- **Key paired 10k-bootstrap findings (3-seed vs 3-seed):**
  - **Both arms significantly beat `B1-600`:** Arm A `dev_math +6.00 pp [+1.11, +11.11]`, `A@2048 +3.56 pp [+0.44, +6.89]`, pooled `tpc −994 [−1,955, −166]` (`−12.5%`), `IFEval +3.96 pp [+0.42, +7.50]`, `BFCL +7.92 pp [+5.00, +10.83]`. Arm B `dev_math +4.44 pp [+0.00, +8.67]`, `boxed +14.22 pp [+9.56, +19.11]`, `A@2048 +4.44 pp [+1.78, +7.56]`, `A@4096 +6.22 pp [+1.78, +10.67]`, `mean_tokens −223 [−379, −67]`, pooled `tpc −1,095 [−1,953, −353]` (`−13.8%`), `IFEval +4.38 pp [+1.25, +7.50]`, `BFCL +6.25 pp [+3.33, +9.17]`.
  - **`Arm B − Arm A`:** Shortest-natural significantly compresses mean math length by **`−162 [−305, −22]`** tokens (`2,621` vs `2,853` on correct traces) and lifts `A@1024/2048/4096` (`+0.7/+0.9/+2.0 pp`) with much lower seed variance (`SD 1.3 pp` vs `6.3 pp`), while unconstrained strict/relaxed accuracy is slightly lower (`−1.56 pp [−5.56, +2.22]` / `−1.78 pp [−5.56, +2.00]`, NS), leaving pooled `tokens/correct` statistically tied (`−101 [−708, +521]` / `−1.5%`).
  - **Formatting vs reasoning:** Closing B1's `6.0 pp` unboxed gap (`76.4% → 88.0% / 90.7%` boxed) explains most of the unconstrained `strict` gain (`relaxed` moved `+1.1 / −0.7 pp`, NS), while Arm B's `−223`-token length cut and `+4.4 / +6.2 pp` `A@2048/4096` gains reflect genuine reasoning-budget compression.
  - **Duplicate `<|turn>model\n` headers:** `13 / 2,130` (`0.61%`) Arm A and `15 / 2,130` (`0.70%`) Arm B (vs `0` for B1-600), exclusively on `ifeval` and `mmlu_pro_non_math` (`0` on `dev_math` and `bfcl`), confirming Halo's `include_marker=True` 3-token header loss leakage. Mask these 3 tokens in future SFT/SMPO rounds.
  - **Next step:** Promote `Arm B` (`shortest_natural_sft`) as primary efficiency-frontier parent (with `Arm A` as high-ceiling baseline) for offline length-aware SMPO polish with header masking fixed.

### Verification & Reconciled Spend (Prompts 21A & 21B1, One Session)
- **Tests:** `python -m pytest tests/edgethink/ -v` run sequentially in two halves (`logs/21a/pytest.log`): **853 passed, 3 skipped, 0 failed** (468+1 Half 1, 385+2 Half 2).
- **check-env:** 13 pass, 1 fail (`whitehalo_1_3_0`, workstation-only), 1 skip (`gpu`).
- **Queues & bucket hygiene:** `modal container list` and `hf jobs ps` empty. Removed `tmp_21b1/b1_step600_master` and non-winning `checkpoints/sft_21a_b1_random_correct_step350` (`15.9 GB`) from HF bucket (both exports and pinned checkpoints remain permanently on Modal Volume; `sft_21a_b1_shortest_natural_step350` kept staged in bucket at `~50.4 GB < 65 GB`).
- **Modal spend (billing report):** **`$7.7544`** of `$8.50` aggregate cap (`#21A $7.7247` of `$8.00`; `#21B1 $0.0297` of `$0.50`; `$30.00` final repro reserve untouched).
- **HF Jobs spend:** **`$2.9761`** of `$6.00` aggregate cap (`#21A $2.0778` across 6 `rtx-pro-6000` jobs = `2,720 s` of `$4.00`; `#21B1 $0.8983` = `1,176 s` of `$2.00`).
- **Commits:** `28349031`, `bf2573f2`, `eca488b3`, `943d3d98`, and this entry.

---

## 2026-12-05 — Wave 1 Parallel Workstreams (`#21C2`, `#21C1`, `#21D`) & Shared Wave 2 Base Merge

*Integrated via `work-21c` (`2aab1aa5`) merge into `work` (`ed859555`); zero protected files touched.*

### Prompt #21C2 — Native Per-Layer Embedding (PLE) Compression in Unmodified vLLM 0.32
- **Code & tests:** `scripts/edgethink/ple_probe_21c2.py`, `tests/edgethink/test_prompt21c2_ple.py` (`5 passed`). Full writeup in `logs/21c2/SUMMARY.md` and `logs/21c2/ple_gpu_report.json`.
- **Container & hardware:** Unmodified `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (`vllm==0.32.0`, `compressed-tensors==0.17.0`, `torch==2.13.0+cu130`) on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`; Blackwell results do not automatically establish portability to older GPU architectures). Zero pip installs, zero vLLM patches, zero custom kernels.
- **Stage 0 (`SUPPORTED_IN_UNMODIFIED_VLLM_0_32`):** Verified `CompressedTensorsEmbeddingWNA16Int` (`_dequant_gather_kernel`, `process_weights_after_loading = pass`) keeps `embed_tokens_per_layer` (`[262144, 10752]`, `5.2500 GiB` BF16) permanently quantized in GPU VRAM. Five schemes passed with `0.0` ref-deq error and strict isolation (`embed_tokens` SHA `0d41d67b...9721` and all `258/258` decoder linears `0` bytes altered): `int8_pack_g128`, `int4_pack_g128`, `int4_pack_g64`, `int4_pack_g32`, `int4_pack_channel`.
- **Stage 1 — `int8_pack_g128` (`8.125 bpw` PLE, `13.218 GB` disk, `-2.584 GiB`):**
  - Resident model weights dropped `15.36 -> 12.78 GiB` (`-2.58 GiB`), KV cache `61.86 -> 64.44 GiB` (`+48,280` tokens); 8-prompt parity `98.40%` top-1 (`7/8` exact greedy, `mean_abs_diff = 0.0995`, finite); 32p × 1024 throughput `1,033.6` vs `1,026.9 tok/s` (`+0.7%`); c=1 median latency `8.492` vs `8.592 ms/tok` (first prompt included Triton JIT compile spike at `13.263 ms/tok`).
  - **RPC note:** Stage 1's `LLM.apply_model` live GPU tensor RPC raised a serialization error because `VLLM_ALLOW_INSECURE_SERIALIZATION=1` was not yet set; fixed before Stage 2 (`9dbf306e`) and scheduled for direct live `EngineCore` INT8 GPU tensor verification in `#21C3`.
  - **1-seed isolated screen (`390` prompts, seed 0, `sympy`):** `dev_math` `54.67%` strict / `62.67%` relaxed (vs BF16 RTX seed-0 ref `54.7%` / `62.7%`), pooled tpc `6,162` strict / `5,375` relaxed, `MMLU-Pro` `70.00%` (STEM `76.8%`; 1-seed point estimate vs BF16 `68.3%`, not a statistically proven gain without multi-seed CI), `0` stutters / `0` collapsed / `0` dup headers. (1-seed screen does not establish statistical losslessness.)
- **Stage 2 — Gated `int4_pack_g128` (`4.125 bpw` PLE, `11.809 GB` disk, `-3.897 GiB`):**
  - **Live `EngineCore` GPU inspection (`gpu_inspect_error: null`):** Verified `language_model.model.embed_tokens_per_layer` = `CompressedTensorsEmbeddingWNA16Int` (`weight_packed [262144, 1344] torch.int32` + `weight_scale [262144, 84] bf16` = `1.3535 GiB` on `cuda:0`), `embed_tokens` = `UnquantizedEmbeddingMethod` (`1.25 GiB`), `layers.0.mlp.gate_up_proj` = `UnquantizedLinearMethod`.
  - Resident model weights dropped `15.36 -> 11.47 GiB` (`-3.89 GiB`), KV cache `61.86 -> 65.76 GiB` (`+72,822` tokens); 8-prompt parity `96.71%` top-1 (`6/8` exact greedy, `mean_abs_diff = 0.3216`, finite); 32p throughput `1,030.6` vs `1,032.4 tok/s`; c=1 median latency `8.349` vs `8.627 ms/tok` (`-3.2%`).
  - **1-seed isolated screen (`390` prompts, seed 0, `sympy`):** `dev_math` `53.33%` strict / `60.67%` relaxed, pooled tpc `6,240` strict / `5,486` relaxed, `MMLU-Pro` `68.75%` (STEM `73.2%`), `0` stutters / `0` collapsed / `0` dup headers.
- **Spend & hygiene (`#21C2`):** Modal `$0.00` (cap `$0.50`); HF Jobs `$1.3628` across 4 jobs (`1,784 s`, cap `$3.00`); `0 GB` checkpoints uploaded to bucket (`tmp_cleaned: true`).

### Prompt #21C1 — Arm B-350 Marlin Sanity Check + Native Humming Dense INT3 Packing
- **Code & tests:** `scripts/edgethink/humming_int3_probe_21c1.py`, `tests/edgethink/test_prompt21c1_int3.py` (`8 passed`). Full writeup in `logs/21c1/SUMMARY.md`, `logs/21c1/arm_b_marlin_report.json`, `logs/21c1/int3_deployment_report.json`, and `logs/21c1/cleanup_manifest.json`.
- **Part 1 — `Arm B-350 Marlin` (`w3_in_w4`, `MarlinLinearKernel`, `3.684 bpw` numerical / `4.250 bpw` physical):**
  - Verified exact SHAs (`arm_b_master 6d288887...eea5`, `arm_b_snapped 17636f67...cd048`, `decoder_linear 8a09f230...bbdd`, `clip_factors 07efb08d...12e5`) and `258/258` byte-exact pack/unpack/dequant parity (`10.169 GB` disk).
  - Resident GPU weights **`10.07 GiB`** (`-5.29 GiB` vs BF16 `15.36 GiB`), KV cache `68.47 GiB` (`1,280,280` tokens); 8-prompt parity vs `Arm B-350` snapped BF16: `99.08%` top-1 (`8/8` exact greedy, `mean_abs_diff = 0.0801`, finite); 32p × 1024 throughput `1,129.2` vs `974.8 tok/s` snapped BF16.
  - **1-seed `n=30` `c=32` matched `dev_math` pilot (`seed 0`, 3 prompt-length tertiles, locked `sympy`; small pilot check, NOT a full multi-baseline benchmark):** `Arm B-350 Marlin` ran `54.496 s` (`1,969.9 tok/s`, strict `19/30 = 63.3%`, relaxed `19/30 = 63.3%`, pooled tpc `5,650` strict / `5,650` relaxed, `2.868 GPU-s/strict` / `2.868 GPU-s/relaxed`) vs `Stock BF16` `86.718 s` (`1,061.3 tok/s`, strict `12/30 = 40.0%`, relaxed `19/30 = 63.3%`, pooled tpc `7,669` strict / `4,844` relaxed, `7.227 GPU-s/strict` / `4.564 GPU-s/relaxed`) — **`2.52×` strict / `1.59×` relaxed GPU-s/correct speedup** on this 30-item 1-seed `c=32` pilot (`0` stutters / `0` collapsed / `0` dup headers).
- **Part 2 — Native Dense INT3 on `HummingLinearKernel` (unmodified vLLM 0.32, `sm_120`):**
  - Pre-gate proved `6/6` `pack_dense_int3`/`unpack_dense_int3` shapes bit-exact vs `humming.ops.pack_weight`/`unpack_weight` and passed single-layer Gemma 4 `gate_up_proj` + `down_proj` GEMM parity across `sym7`, `signed8`, and `affine8_int3` (`gate_up_proj cos=1.0`, `down_proj cos=0.999994`).
  - **Test 1 (`sym7_stock`, `{-3..3}`, `3.500 bpw` physical):** `VERIFIED_HUMMING_INT3` — `9.69 GiB` (`-5.67 GiB`), `97.74%` top-1 (`7/8` greedy), `1,440.9 tok/s` (`+27.8%` vs `1,127.2` snapped BF16).
  - **Test 2 (`5d_signed8`, `{-4..3}`, `3.500 bpw` physical, no ZP, B1-600 SHA `b6bfa107...d58f`, `#21B1` teacher KL `0.1309`):** `VERIFIED_HUMMING_INT3` — `9.70 GiB` (`-5.66 GiB`), `98.68%` top-1 (`8/8` greedy), `1,406.5 tok/s` (`+36.6%` vs `1,029.5` snapped BF16).
  - **Test 3 (`5c_nosmooth`, `{0..7}` + packed 3-bit ZP, `3.59375 bpw` physical, B1-600 SHA `94f76a88...096b`, `#21B1` teacher-relative `KL(pT‖pQ) = 0.1034` vs `0.1033` for `5c`):** `VERIFIED_HUMMING_INT3` — `9.76 GiB` (`-5.60 GiB`), `98.68%` top-1 (`8/8` greedy), `1,306.4 tok/s` (`+33.7%` vs `977.3` snapped BF16).
  - **Optional Test 4 (`mixed_w3_w4_b1`):** `FAILED_AT_PACKING` due to hardcoded `group_size=32` instead of B1's `group_size=64`; fixed locally in `humming_int3_probe_21c1.py` (`2aab1aa5`) for bounded `#21C3` retry.
- **Spend & hygiene (`#21C1`):** Reconciled Modal billing report `$0.2745` across 2 CPU staging copies (`ap-06QFa32mMHsyD7CwTTyAUK` `$0.2634`, `ap-wDHB19FL8GDCHlNrjMmfOF` `$0.0111`; cap `$0.50`); HF Jobs `$1.8081` across 3 jobs (`2,367 s`; cap `$3.00`); held at most one 15.9 GB master in `tmp_21c1/` at a time (`peak <= 66.37 GB`), cleaned `tmp_21c1/` to `(empty)`.

### Prompt #21D — Bounded Off-Policy SMPO Pilot from `Arm B-350` (Failed Advancement Gate at Seed 0)
- **Code, recipe & tests:** `configs/edgethink/recipes/smpo_arm_b_21d.yaml`, `scripts/edgethink/{smpo_21d_data,modal_smpo_21d}.py`, `tests/edgethink/test_prompt21d_smpo.py` (`10 passed`). Full writeup in `logs/21d/SUMMARY.md` and `logs/21d/RUN_LOG_21d.md`.
- **Engineering & preflight findings (zero `halo/` edits):**
  - Dual-pathway 3-token `[105, 4368, 107]` (`<|turn>model\n`) header masking verified via CPU + live H200 autograd (`0.0` gradient on leading 3 tokens in both `chosen_sft_loss` and `margin_loss`; mid-completion gradients preserved; `NO_THINK_SENTINEL` clean).
  - `ReplayAwareSMPOObjective` fixed Halo's asymmetric-clipping bug on `chosen == rejected` replay rows (where unmodified Halo produced `0.179–0.558` step-0 and up to `4.48` mid-run spurious margin loss; masked to exact `0.0` while preserving `1.0 * chosen_sft_loss`).
  - Step-0 64-pair audit on historical `B1-600` pairs (`smpo_pairs.jsonl` SHA `d7227d0f...08dde`) showed `Arm B-350` already preferred `chosen > rejected` on `87.5%` unclipped (`+0.0553 ± 0.0518`) / `68.75%` clipped (`+0.0258 ± 0.0469`). Calibrated `beta = 2.0`, `initial_margin = 0.05 -> target_margin = 0.20` (`chosen_sft_ratio = 1.0`, `1,408` train rows = `938` math + `470` replay, `0` truncations, `0` eval overlap).
- **150-step continuous training & checkpoint artifacts (`runs/smpo_21d_arm_b_step350/pinned/checkpoint-150`, immutable — preserved in HF bucket):**
  - Master SHA-256 `433ed4451a87739ebb5a15e71577fde907b9d502fcadb2d1c8a1b3e3b9663c68`; snapped export `checkpoints/smpo_21d_arm_b_step150` (`258/258` on grid, SHA-256 `8fe4af7d9e740caf359db937de1dcee5704ad6074700ad3697fbb96c403619ef`).
  - Held-out `eval_loss`: `0.4307 -> 0.4279 (50) -> 0.4270 (100) -> 0.4264 (150)`; active math margin rate `81.9% -> 95.8% -> 98.5%`; max masked replay margin loss `0.0` (blocking up to `4.48` raw); code flips `0.217%` vs `Arm B-350` (`0.710%` vs `B1-600`, `1.586%` vs stock); probe KL (`52,021` tok): `KL(pT‖pM) = 0.05411`, `KL(pT‖pQ) = 0.06647`, `KL(pM‖pQ) = 0.09845`.
- **Stage-1 Seed-0 HF evaluation (`6b146fdc5f905d98005c76d6`, `rtx-pro-6000`, `710` prompts, `453 s`, `$0.3460`):**
  - `dev_math`: `52.00%` strict (`-0.67 pp`, 95% CI `[-6.67, +5.33] pp` vs `Arm B-350` s0 `52.67%`) / `53.33%` relaxed (`+0.00 pp`, CI `[-6.00, +6.00] pp`); pooled strict `tpc = 7,054.7` (`+4.12%`, 95% CI `[-10.33%, +20.57%]` vs `6,775.3`), pooled relaxed `tpc = 6,878.4` (`+2.81%`, 95% CI `[-10.89%, +18.66%]` vs `6,690.6`); `A@1024/2048/4096 = 7.33 / 22.00 / 40.67%`; boxed `92.67%`; mean tok `3,668` (`2,572` ok / `4,856` bad).
  - General suites preserved: `IFEval = 83.12%` (`+0.00 pp`), `MMLU-Pro = 63.75%` (`-1.67 pp`, STEM `67.86%`), `BFCL = 86.88%` (`-1.25 pp`); `0` stutters / `0` collapsed; `dup_headers = 8/710` (exact same 5 inherited `Arm B-350` `pos=0` prompts + 3 answer-tail prompts).
  - **Accurate gate framing:** Clean **failed advancement gate for this specific historical-pair configuration** (`Arm B-350` already satisfied `87.5%` of `B1-600` pairs unclipped; `0.217%` code flips). Because single-seed 95% CIs still permit moderate beneficial effects (`-10.3%` to `-10.9%` `tpc`), this is **not** proof that off-policy SMPO is generally ineffective; Seeds 1–2 and chosen-only SFT control were not launched (zero extra GPU spend on `#21D`).
- **Spend (`#21D`):** Modal `$4.8917` (cap `$6.50`, `$30` reserve untouched); HF Jobs `$0.3460` (cap `$3.50`); bucket `66.48 GB` (`#21D` checkpoint preserved immutably).

---

## 2026-12-05 — Wave 2 Workstream #21C3 (Combined Decoder + PLE Deployment Verification, Mixed `W3/W4` Hybrid & `5d_signed8` Screen)

- **Frozen Wave 2 base commit (Phase 0):** `4d6cad30f02bbfd871f61e2815280b2f385cda40` (merged `work-21c` `2aab1aa5` into `work` `ed859555`, fixed `logs/21c1/SUMMARY.md` KL typo to `0.1034 / 0.1033`, updated test inventories, `876 passed, 3 skipped, 0 failed`, `check-env` `13 pass / 1 fail [whitehalo_1_3_0] / 1 skip`, zero protected files modified).
- **Code, tests & local reports:** `scripts/edgethink/combined_deploy_21c3.py`, `tests/edgethink/test_prompt21c3_combined.py` (`5 passed`). Full reports in `logs/21c3/{SUMMARY.md,combined_deploy_report.json,mixed_w3w4_humming_report.json,signed8_screen_report.json,cleanup_manifest.json,stage_a_paired_bootstrap.json,RUN_LOG_21c3.md,trajectory_record.json}`.
- **Container & hardware:** Unmodified `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (`vllm==0.32.0`, `compressed-tensors==0.17.0`, `humming-kernels`, `torch==2.13.0+cu130`) on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`; Blackwell results do not automatically establish portability to older GPU architectures). Zero pip installs, zero vLLM patches, zero custom kernels, zero protected files touched.
- **Combined GPU Serving, Live `EngineCore` RPC (`gpu_inspect_error: null` on all 5 configs), Parity & Latency:**
  - **Config 1 (`Arm B-350 Marlin + INT8 PLE`, `VERIFIED_COMBINED_MARLIN_PLE_INT8`):** `3.684` numerical / `4.250` physical decoder bpw + `8.125 bpw` PLE (`6.886 GiB` disk); live GPU `168` `MarlinLinearKernel` + `CompressedTensorsEmbeddingWNA16Int` (`2.6660 GiB`, `has_bf16_weight=false`) + `embed_tokens` BF16 (`1.25 GiB`); resident weights **`7.49 GiB`** (`-2.58 GiB` vs Marlin `10.07`, `-7.87 GiB` vs BF16 `15.36`), KV cache `69.63 GiB` (`1,302,046` tok), peak CUDA alloc `81.99 GiB` (`util=0.85`); 8-prompt parity **`99.20%`** (`7/8` greedy, `0.0791`, finite) vs Marlin BF16-PLE / `98.87%` vs snapped BF16; warmed c=1 median **`4.607 ms/tok`**; 32p×1024 **`1,226.6 tok/s`**.
  - **Config 2 (`Arm B-350 Marlin + INT4 PLE`, `VERIFIED_COMBINED_MARLIN_PLE_INT4`):** `5.574 GiB` disk; live GPU `168` `MarlinLinearKernel` + `CompressedTensorsEmbeddingWNA16Int` (`1.3535 GiB`); resident weights **`6.18 GiB`** (`-3.89 GiB` vs Marlin, `-9.18 GiB` vs BF16), KV cache `70.95 GiB` (`1,326,624` tok), peak CUDA alloc `81.99 GiB`; parity **`97.27%`** (`7/8` greedy, `0.2886`, finite) vs Marlin BF16-PLE / `97.34%` vs snapped BF16; warmed c=1 median **`4.712 ms/tok`**; 32p×1024 **`1,186.0 tok/s`**.
  - **Config 3 (`5c_nosmooth Humming + INT8 PLE`, `VERIFIED_COMBINED_HUMMING_PLE_INT8`):** `3.59375 bpw` physical == numerical decoder + `8.125 bpw` PLE (`6.589 GiB` disk, `258/258` exact `94f76a88...096b`); live GPU `168` `HummingLinearKernel` (3-bit + 3-bit ZP) + `CompressedTensorsEmbeddingWNA16Int` (`2.6660 GiB`); resident weights **`7.17 GiB`** (`-2.59 GiB` vs `5c` `9.76`, `-8.19 GiB` vs BF16), KV cache `69.90 GiB` (`1,306,940` tok); parity **`99.01%`** (`8/8` greedy, `0.0735`, finite) vs `5c` Humming / `98.88%` (`8/8`) vs snapped BF16; warmed c=1 median **`4.675 ms/tok`**; 32p×1024 **`1,250.9 tok/s`**.
  - **Config 4 (`5c_nosmooth Humming + INT4 PLE`, `VERIFIED_COMBINED_HUMMING_PLE_INT4`):** `5.277 GiB` disk; live GPU `168` `HummingLinearKernel` + `CompressedTensorsEmbeddingWNA16Int` (`1.3535 GiB`); resident weights **`5.86 GiB`** (`-3.90 GiB` vs `5c`, `-9.50 GiB` vs BF16 — `2.62×` weight reduction; note `5.86 GiB` resident weights alone do not guarantee 8 GB GPU operation due to CUDA context, runtime workspace, activations, KV cache, and `sm_120` kernel requirements), KV cache `71.21 GiB` (`1,331,481` tok); parity **`95.97%`** (`6/8` greedy, `0.2481`, finite) vs `5c` Humming / `95.83%` vs snapped BF16; warmed c=1 median **`4.663 ms/tok`**; 32p×1024 **`1,258.5 tok/s`**.
  - **Priority 3B (`Arm B-350` Mixed `W3/W4` `g=64` Humming+Marlin, `VERIFIED_MIXED_W3W4`):** Native heterogeneous dispatch — **`42` `HummingLinearKernel`** (`gate_up_proj`, physical 3-bit) + **`126` `MarlinLinearKernel`** (`qkv/o/down`, physical 4-bit) + `334` unquantized, exact `258/258` `8a09f230...bbdd`, physical == numerical **`3.684 bpw`** (`9.214 GiB` disk with BF16 PLE), resident weights **`9.78 GiB`** (`-0.29 GiB` vs Marlin `w3_in_w4`), parity **`99.21%`** (`8/8` greedy) vs Marlin / `99.08%` (`8/8`) vs snapped BF16, warmed c=1 median **`4.562 ms/tok`**, 32p×1024 **`1,248.6 tok/s`** (`+10.6%` vs Marlin `1,129.2`).
- **Behavioral Evaluations (Seed 0, Locked `sympy` Math Grader; 1-seed checks do NOT prove statistical losslessness or superiority):**
  - **`Arm B-350 Marlin + INT8 PLE` (710p, `4,836.6 tok/s`, `0` fails):** `dev_math` `59.33%` strict / `59.33%` relaxed (`+6.67 pp [+1.33, +12.67]` / `+6.00 pp [0.00, +12.00]` vs `Arm B-350` s0 `52.67% / 53.33%`), pooled `tpc = 5,946.0` strict / `5,946.0` relaxed (vs `6,775.3 / 6,690.6`), `A@1024/2048/4096 = 8.7 / 22.7 / 45.3%`, boxed `95.3%`, trunc `4.7%`; `IFEval = 80.00%` (`-3.12 pp [-8.12, +1.88]`), `MMLU-Pro = 64.58%` (`-0.83 pp [-5.83, +4.17]`, STEM `64.3%`), `BFCL = 86.25%` (`-1.88 pp [-4.38, 0.00]`); `0` stutters / `0` collapsed / `9` dup hdr (`5` at `pos0`).
  - **`Arm B-350 Marlin + INT4 PLE` (710p, `5,129.0 tok/s`, `0` fails):** `dev_math` `54.67%` strict / `55.33%` relaxed (`+2.00 pp [-4.67, +8.67]` / `+2.00 pp [-4.00, +8.00]`), pooled `tpc = 6,722.3` strict / `6,641.3` relaxed, boxed `92.0%`, trunc `7.3%`; `IFEval = 81.88%` (`-1.25 pp`), `MMLU-Pro = 60.83%` (`-4.58 pp [-10.00, +0.83]` vs `Arm B` s0; **`-7.50 pp [-12.92, -2.08]` vs BF16 s0**, driven by non-STEM `58.7%`), `BFCL = 85.00%` (`-3.12 pp`); `0` stutters / `0` collapsed / `6` dup hdr (`5` at `pos0`).
  - **`5c_nosmooth Humming + INT4 PLE` (390p, `5,317.5 tok/s`, `0` fails):** `dev_math` `40.00%` strict / `43.33%` relaxed, pooled `tpc = 9,735` strict / `8,986` relaxed, boxed `79.3%`, trunc `8.7%`, `MMLU-Pro = 57.92%` (`55.4%` STEM), `0` stutters / `0` collapsed / `0` dup hdr (vs `#21B1` `5c` 3-seed `40.9% / 44.9%`, `59.4%` MMLU-Pro).
  - **Priority 3C — `5d_signed8` Humming (`3.500 bpw`, BF16 PLE, 390p, `5,329.1 tok/s`, `0` fails):** `dev_math` `34.00%` strict / `44.67%` relaxed (`-8.7 pp` strict vs `5c` s0 `42.7%`), pooled `tpc = 12,089` strict / `9,202` relaxed, boxed `63.3%`, trunc `14.7%`, `MMLU-Pro = 57.92%`, `1` collapsed (`NO-GO` for zero-shot replacement of `5c_nosmooth`; validates `#21B1`'s `+26.6%` higher teacher KL).
- **Flagship recommendation (`#21F`):** Promote **`Arm B-350 + INT8 PLE`** (`7.49 GiB` verified with Marlin; `~7.20 GiB` projected if composed with the newly verified native mixed `W3/W4` Humming+Marlin decoder) as primary flagship, with `5c_nosmooth Humming + INT8/INT4 PLE` (`7.17 / 5.86 GiB`) as the ultra-compact uniform-W3 tier pending `#21B2` recovery.
- **Spend & bucket hygiene (`#21C3`):** Modal **`$0.0203`** of `$0.50` cap (`ap-YfnrlKQqPStNcsbJtCTWqH` `$0.0083`, `ap-EViV5foxN7pgenNME5HQUU` `$0.0120`; `0` GPU min; `$30` reserve untouched); HF Jobs **`$2.5339`** of `$4.00` cap (`55.28` billed GPU-min across 3 jobs: `6b14885cdccc34da94554228` `582 s` `$0.4446`, `6b148b56dccc34da94554cb2` `1,167 s` `$0.8915`, `6b14913b5f905d98005d22b1` `1,568 s` `$1.1978`; `$3.60` abort and `$20` reserve untouched). Peak bucket `82.47 GB <= 82.5 GB` (at most 1 master staged at a time); `tmp_21c3/` purged to `(empty)` and bucket back to `66.60 GB` with all 4 immutable checkpoints (incl. `smpo_21d_arm_b_step150`) intact; `hf jobs ps` and `modal container list` empty; `tmp_cleaned: true` on all 3 jobs.

## 2026-12-06 — Wave 2 Workstream #21B2 (Isolated Trainable Asymmetric W3 Quantizer `5c_nosmooth` & Strictly Gated QAD Recovery Pilot)

*Integrated from `logs/21b2/RUN_LOG_21b2.md` via the `work-21b2` (`956620b2`) merge into `work` (`00c3510e`); the recipe was registered in the shipped-recipe lists at `193f1f10`. The record below is the workstream's own, unchanged; its artifacts are archived with SHA-256 in `logs/21b2/ARTIFACT_SHA256_MANIFEST.json` and in the bucket under `archives/21b2/`.*

- **Branch / Worktree:** `work-21b2` (branched from frozen Wave 2 base `bfb23ac6`). Final code commit `956620b2` (zero `Co-Authored-By:` trailers; zero edits to `halo/`, `quantization/ste.py`, `quantization/fixed_clip.py`, `docs/RUN_LOG.md`, or protected test files).
- **Verdict:** **`CLEAN_NO_GO_STOP_AT_SEED0`** (predefined graduated Seed-0 advancement gate enforced cleanly; Seeds 1–2 skipped).
- **Pre-Gate A (`logs/21b2/pregate_a_reconcile.json`, CPU `$0`):** All 9 manifests/weights/moments/prompts/grader/image/GPU/concurrency inputs identical between `#20b` `5c` (`46.0%`, 390p) and `#21B1` `5c` (`42.7%`, 710p); `7/150` identical completions and `142/143` diverged completions share `>= 10` opening tokens (median `233`, max `2,203`) before diverging at `T=1.0` from queue-mixture FP nondeterminism.
- **Pre-Gate B (`logs/21b2/pregate_b_init_screen.json`; Modal `ap-kor3fDPgdU35DNG9iWzKd8`, `260.7s`, `$0.41`; HF `6b1498da5f905d98005d3e3e`, `460s`, `$0.35`):**
  - `B1-600 -> 5c_nosmooth`: SHA `94f76a88...096b`, `affine_params` SHA `fa443ad2...194e1`, `KL(pT||pQ) = 0.1032`, `top1_T = 91.86%`.
  - `Arm B-350 -> 5c_nosmooth` (fresh moments `776e09cd...48c5`): SHA `785d7c7e...bbf6`, `affine_params` SHA `fa79702f...efa7`, `KL(pT||pQ) = 0.1133`, `top1_T = 91.85%`; Seed-0 390p: `50.67%` strict / `50.67%` relaxed (`88.0%` boxed, `7,709.0` strict & relaxed `tpc`, `61.67%` MMLU-Pro, `0` dup headers/stutters/collapse) — failed pre-registered relaxed gate (`+2.67 pp < +3.0 pp` vs `#21B1`; `+1.33 pp` relaxed and `+53.9` worse relaxed `tpc` vs `#20b` on matched 390p). Retained `clean_scientific_b1_600`.
  - Documented `#21C3` `5d_signed8` screen (`6b14913b5f905d98005d22b1`): `34.0%` strict / `44.7%` relaxed, `12,089` strict / `9,202` relaxed `tpc`, `57.9%` MMLU-Pro, `1` collapsed — confirms `5c_nosmooth` as primary uniform-W3 grid.
- **Code & Verification:** Added `quantization/affine_ste.py`, `scripts/edgethink/{pregate_21b2,train_qad_21b2,modal_qad_21b2}.py`, `configs/edgethink/recipes/qad_w3_affine_21b2.yaml`, `tests/edgethink/test_prompt21b2_affine_ste.py` (**17/17 CPU tests passed**).
- **Entry Gate #4 Smoke (`logs/21b2/preflight_qad_smoke.json`, Modal `ap-jRqEVYps6QxpKcEMADar0k`, `502.4s`, `$0.79`):** Step-0 exact parity (`94f76a88...096b`), live QAD header-mask proof passed on both `distillation_loss` and `sft_loss`, `258/258` finite nonzero grads, `0` buffer/non-decoder grads, `60.93 GB` peak VRAM, bit-exact `0->2` vs `0->1->2` resume (`step2_loss = 0.13260928`, `diff = 0.0`, identical 258-layer snap SHA `91a53d3a...241c`), `258/258` Humming dense INT3 round-trip (`max_abs_diff = 0.0`).
- **250-Step Native Halo QAD (`qad_w3_affine_21b2.yaml`, `mix_75_25_v4`, `bs=4, ga=2, lr=6e-6`, cosine, `warmup=15`, `AdamWBF16`):**
  - Leg 1 (`0->125` + gate, `ap-FIkxa0aKLDbdEg1gmFF6QJ`, `972.0s`, `$1.51`): `eval_distillation_loss` `0.11890 -> 0.08824 (50) -> 0.08245 (100)`; Step-125 gate `healthy=True`, `0.3338%` code flips, `258/258` buffers unchanged, `0` empty/dup headers/stutters/collapse.
  - Leg 2 (`125->250` exact resume, `ap-bVyeoY5D0NSdQ1KhP7OQvv`, `902.5s`, `$1.40`): `eval_distillation_loss` `0.08025 (125) -> 0.07901 (150) -> 0.07715 (200) -> 0.07680 (250, -35.4%)`; `2,960` total assistant headers masked across Legs 1+2.
  - Pin & Export (`logs/21b2/pin_export_step250.json`, `ap-b8q2oMxf2l0J4ceMm3v27B`, `310.0s`, `$0.49`): pinned `runs/qad_21b2_affine_w3/pinned/checkpoint-250`; exported clean BF16 snap `checkpoints/qad_21b2_affine_w3_step250` (`model.safetensors` SHA `a3d03342...ea2f6`, snapped decoder SHA `b44b67d9...9c0e`, `516` buffer keys dropped, `0.3772%` code flips, `258/258` Humming dense INT3 `max_abs_diff = 0.0`); full-vocab `KL(pT||pQ) = 0.0667` (`-35.4%`, below `KL(pT||pM) = 0.1063`), `top1_T = 93.57%`.
- **Stage-1 Matched Seed-0 710p Eval (`logs/21b2/scores_21b2.json`, HF `6b14aa415f905d98005d8c7e`, `474s`, `$0.36`, `710/710`, `4,572.5 tok/s`):**
  - `dev_math`: **44.00% strict** (`+1.33 pp` vs `5c` S0, `95% CI [-6.7, +10.0]`), **52.67% relaxed** (`+4.67 pp` vs `5c` S0, `[-2.7, +12.0]`), `71.33%` boxed valid (`-10.0 pp`), `mean_tokens = 3,879.6`, **strict `tokens/correct` = `8,817.2`** (`-87.9`), **relaxed `tokens/correct` = `7,366.3`** (`-549.4`).
  - General & Health: `MMLU-Pro = 60.83%` (`-0.42 pp`; STEM `60.71%`), **`IFEval = 83.75%`** (`+6.25 pp`, `[0.0, +12.5]`), `BFCL = 84.38%` (`-3.13 pp`), `0` duplicate headers / `0` stutters / `0` collapse.
  - Against `Arm B-350` seed 0 (`3.684` numerical / `4.250` physical Marlin / `3.684` physical mixed W3/W4 Humming+Marlin bpw; `#21C3`'s `INT8 PLE` pairing at `7.49 GiB` resident weights): `-8.67 pp` strict `[-16.0, -1.3]`, `-0.67 pp` relaxed `[-6.7, +5.3]`, `+2,041.9` strict `tokens/correct` `[+777, +3,715]`. `Arm B-350` stays the flagship candidate; `#21B2` step 250 (`3.594 bpw`) is not promoted.
- **Budget & Cleanup (`logs/21b2/cleanup_manifest.json`):** Modal total **`$5.10 / $8.00`** (`49.25 / 95` H200 min); HF total **`$0.71 / $3.00`** (`15.57 / 65` RTX min); `$30` Modal & `$20` HF reserves untouched; `tmp_21b2/` deleted (`0` files remaining, bucket `66.68 GB < 80 GB`); empty `modal container list` and `hf jobs ps`.
- **Transcript:** `logs/21b2/trajectory_record.json` (`66a830e2-76c8-4d48-a282-240e480e110d`, `0` secret regex hits).

## 2026-12-06 — Diagnostics A & B (oracle archive analysis on B1-600; directional boundary-distance audit of 258 linears)

*Integrated from `logs/21_handoff/SUNDAY_AUDIT_HANDOFF.md` Section 3 and `logs/21_diag/diag_{a_oracle,b_boundary}_report.{md,json}`. No GPU; no Hugging Face job.*

### Diagnostic A — exact oracle archive analysis (`B1-600`, workstation CPU, `$0.00`)
- **Code & tests:** `scripts/edgethink/diag_a_oracle_archive.py`, `tests/edgethink/test_diag_a_oracle_archive.py` (`6 passed`).
- **Inputs verified:** SHA-256 of `groups.jsonl` (`6b8b6eaf...1758`) and `grades.jsonl` (`e1e7bb9b...3da5`); `1,865 x 8 = 14,920` trajectories; all `255` nonempty subsets per problem (`475,575` subsets per regime); gold-independent SymPy clustering (`0` non-transitive groups, `0` mixed-verdict clusters); analytical uniform tie-breaking; `10,000`-draw problem-level bootstrap.
- **Strict plurality accuracy, unbounded:** `K=1: 47.98% [46.30, 49.64]`, `K=2: 56.15%`, `K=4: 62.41%`, `K=8: 66.07% [63.98, 68.11]` (`+18.09 pp`); relaxed plurality `52.97% -> 66.92%`.
- **Oracle `pass@8`:** `76.09%` strict (`78.34%` relaxed), a `10.02 pp` strict oracle-to-plurality gap (`63.01%` wrong-answer concentration on `w >= 2`, `11.05%` tie rate, `99.36%` valid coverage). Strict majority (`> K/2` of all `K`): `46.81%` at `K=8` (`43.11%` abstentions).
- **Cost of voting (strict plurality, pooled tokens per correct):** `K=1: 7,358`, `K=4: 22,624` (`3.08x`), `K=8: 42,744` (`5.81x`).
- **Retrospective completion budgets (cost `min(L, B)`):** `B=4096`, `K=4`: `53.64%` at `20,799` (`2.83x`); `K=8`: `58.09%` at `38,416` (`5.22x`). `B=2048`, `K=8`: `31.85%` at `44,686`. `B=1024`, `K=8`: `12.20%` at `64,270`.
- **Guardrail:** filtering natural completions by length after the fact is not a trained or prompted short-horizon policy.

### Diagnostic B — directional boundary-distance audit (`258` linears, Modal CPU, `$0.1450`)
- **Code & tests:** `scripts/edgethink/diag_b_boundary_audit.py`, `tests/edgethink/test_diag_b_boundary_audit.py` (`8 passed`).
- **Apps (`edgethink-21-diag-b`, 8 vCPU / 16 GiB, no GPU):** `ap-f0buGBLmmz1fMI8CLXWGQk` (first pure-Python pass, stopped, `$0.090961`) and `ap-SPFH7Fi6YcTXODNDTwKJeX` (C99 + OpenMP audit, `375.63 s`, `$0.054060`); **`$0.145021`** against a `$0.50` cap.
- **Inputs verified:** all 5 immutable checkpoints by SHA-256 on the Volume; B1 clip factors (`07efb08d...12e5`); `#21B2` affine buffers (`fa443ad2...194e1`, start snap `94f76a88...096b`, `258/258` zero drift); the C kernel bit-for-bit against pure Python.
- **Sign alignment `P(sgn r_0 = sgn dw)` against a `50.000%` within-layer permutation null (`3,890,216,960` decoder weights per pair):** `B1-600 -> Arm A-350` `50.025%`; `B1-600 -> Arm B-350` `50.024%`; `Arm B-350 -> SMPO-21D` `49.959%`; `B1-600 (5c_nosmooth) -> #21B2 step 250` `50.126%`, rising with `|dw|/s_0` to `+0.711 pp` in `[0.05, 0.1)` and `+1.880 pp` in `[0.1, 0.25)`.
- **Most master movement changes no code:** `99.15%` (Arm A), `99.14%` (Arm B), `99.45%` (SMPO-21D) and `99.46%` (`#21B2`) of moved weights stay on their initial code and carry `98.4-99.2%` of total `dw^2`. Mean `|dw|/s_0` is `0.0052-0.0053` (SFT), `0.0019` (SMPO, `68.29%` exact-zero BF16 updates) and `0.0078` (`#21B2`); `p99 < 0.046` bin widths in all four pairs.
- **Which weights flip:** flipped weights start `0.007-0.030` bin widths from their directional boundary (about `0.505` for unflipped). On B1, `18-21%` of flips come from group-scale shifts (`0.579%` total against `0.473%` frozen-scale in Arm A; `0.213%` at `dw = 0`); `#21B2`'s frozen affine buffers give `0.000%` scale or zero-point changes (`0.377%` total = frozen-scale).
- **Arm A against Arm B from `B1-600`:** master `dw` cosine `0.3072`, sign agreement `68.19%`, `8,723,073` shared exact-code flips (`0.224%`, Jaccard `0.2392`), `0.355%` Arm A-only, `0.358%` Arm B-only, `17` conflicting-direction flips in `3,890,216,960` (all `k_proj` W4).
- **Guardrail:** endpoint displacements measure net movement only. They say nothing about gradient norms or transient oscillation, boundary geometry is not evidence of harmful optimization, and same-objective continuation on a new grid (`#21B2`) is a different regime from cross-objective adaptation on a converged grid (Arms A/B, SMPO-21D).

## 2026-12-06 — Prompt #21Q with #22A closure: quantization-boundary plasticity (QEP) pilot, four arms, 100 steps each

*Integrated from `logs/21q/{SUMMARY.md,RUN_LOG_21q.md,qep_pilot_report.json}` via the `work-21q` merge into `work` (`67ce565b`). This entry is the corrected record: it applies the 13 corrections of spec `#22A` and replaces the Stage-1 wording of the workstream's first log. Status **`CLOSED`**, with one measurement not taken (the Arm D probe, below). Artifacts are archived with SHA-256 in `logs/21q/ARTIFACT_SHA256_MANIFEST.json` and in the bucket under `archives/21q/`.*

- **Branch / commits:** `work-21q`, branched from `956620b2`; Stage 0 and Stage 1 by the Antigravity session, Arm D and closure at `596b640a` (Claude Code). Protected files untouched. Code: `scripts/edgethink/{qep_21q,modal_qep_21q}.py`, `tests/edgethink/test_prompt21q_qep.py` (with `test_prompt21b2_affine_ste.py`: `31 passed`).
- **Design:** fixed-grid affine W3 (`5c_nosmooth`, `g=32`) QAD from `B1-600`, `100` steps, `mix_75_25_v4`, `seed=42`, `warmup=10`, frozen `affine_params` `fa443ad2...194e1`, step-0 snap `94f76a88...096b` in every arm. Arm A `orig` (master as trained), Arm B `centered` (`w_0 = w_hat`), Arm C `dither` (one within-bin offset at initialization, served codes unchanged), Arm D `centered_highlr` (Arm B at `lr = 6e-5`, 10x). Arms A-C use `lr = 6e-6`.
- **Start parity:** step-0 held-out eval (`0.11889951` / `0.41521349`) and step-1 logged scalars (`loss 0.1143112`, `grad_norm 2.03125`, `7,303` tokens) are equal across A, B, C and D. Exact tensor-gradient parity is a CPU unit-test result; on the GPU the arms' gradient hashes differ and post-clip norms agree to about `1e-4`.
- **Stage 0, retrospective CPU counterfactual (`ap-T92r7UEFbaK6J2z39NlCE1`, `881.6 s`, `$0.1251`, no GPU):** on `#21B2`'s step-250 displacement, flips of `0.3772%` (A), `0.0001%` (B) and `0.7033%` (C); a mobility-matched learning-rate multiplier of about `10x` for the centered start, which did not hold live (Arm D below).
- **Stage 1 (1 x H200 each):**

  | Arm | App | Seconds | Billed | Held-out `eval_distillation_loss` 0 / 25 / 50 / 75 / 100 | Change | Codes flipped at step 100 |
  |---|---|---:|---:|---|---:|---|
  | A `orig` | `ap-ivjK8frGKDJV8zHvmPF1Ga` | 1,317.5 | `$2.0593` | `0.11890 / 0.09583 / 0.08814 / 0.08583 / 0.08531` | `-28.25%` | `0.2164%` (`8,419,730`; `258/258` layers) |
  | B `centered` | `ap-iChoClnt2eSzV4tvLg9oUa` | 856.6 | `$1.3343` | `0.11890 / 0.11885 / 0.11887 / 0.11883 / 0.11882` | `-0.07%` | `0.000083%` (`3,230`; `4/258` layers, `5` by two or more bins) |
  | C `dither` v1 | `ap-6lKAT0N4vrXsBaXIeFERB5` | ~435 | `$0.5615` | interrupted at step `35` (workspace limit) | — | — |
  | C `dither` v2 | `ap-0OVAXUofWHHuB9ooB3b28K` | 895.3 | `$1.3945` | `0.11890 / 0.09685 / 0.09072 / 0.08748 / 0.08654` | `-27.22%` | `0.4098%` (`15,943,470`; `258/258` layers) |
  | D `centered_highlr` | `ap-F5ndC9MUKeun8Ju5PBUCuV` | 873.7 | `$1.3431` | `0.11890 / 0.11765 / 0.10849 / 0.10496 / 0.10425` | `-12.32%` | `0.0057%` (`222,983`; `180/258` layers, `8.9%` by two or more bins) |

  Every run: `0` non-finite values, `258/258` buffers invariant, `72.47 GB` peak. Arm B's quantized network is almost unchanged, not bit-identical.
- **Shared full-vocabulary KL probe, Arms A-C (`ap-7u3OAXIGRvARhrrUFJrLOX`, `203.3 s`, `$0.3349`; `32` rows, `52,021` tokens):** `KL(pT||pQ)` `0.10320` at step 0; `0.07453` (A), `0.10312` (B), `0.07462` (C) at step 100. Paired row bootstrap (`10,000` draws, seed `20261206`, checkpoints fixed): `B - A = +0.02859 [+0.02369, +0.03633]`, `p_two_sided < 2e-4`; `B - C = +0.02850 [+0.02366, +0.03612]`, `p_two_sided < 2e-4`; `C - A = +0.00009 [-0.00068, +0.00085]`, `p_two_sided = 0.7726`; `B - step0 = -0.00008`, `p_two_sided = 0.0894`. Arm B's master: `KL(pT||pM) = 1.98999`, `19.3x` its own step-0 `0.10320` (the earlier `47x` compared two different masters and is withdrawn).
- **Arm D preflight (`ap-zcWhLzGO4pK5IsAdf7Yh7G`, `198.8 s`, `$0.4696`):** PASSED. Five steps, losses `0.11431, 0.09820, 0.10677, 0.12671, 0.13798`, `0` non-finite, `58` flips, `weight_decay 0.0` in both live groups at every step, applied LR `0, 6e-6, 1.2e-5, 1.8e-5, 2.4e-5`; no checkpoint kept.
- **Arm D, 100 steps:** recovers `43.5%` of Arm A's held-out distillation gain (`37.9%` of its SFT-loss gain) from the centered start; mean / p99 / max `|dw|/s_0` `0.04448 / 0.19561 / 17.63`; `99.97%` of `dw^2` changed no code; `weight_decay 0.0` at all `100` steps; checkpoint `/mnt/halo/runs/qep_21q/centered_highlr/checkpoint-100` (snapped SHA `40082e4a574a878f...`).
- **Arm D probe — NOT RUN.** Settled gross after the run was `$7.6222`; the two-endpoint probe (`step0_centered`, `step100_centered_highlr`) is expected at `$0.24-0.30` and would end above the `$7.85` abort. There is no full-vocabulary KL or bootstrap comparison for Arm D, and the `step0_centered` parity rests on bit-identical weights (`max |w_0 - w_hat| = 0.0`), not on a second measurement.
- **What the pilot supports:** with a master placed exactly on its codes, 100 steps of QAD at the base learning rate leave the served model where it started while the master drifts; the master's within-bin position at the start matters. Open-loop STE wind-up is an interpretation that fits this, not an isolated mechanism.
- **What it does not support:** no equivalence of Arm C and Arm A (no margin was pre-specified); no claim that more flips mean better adaptation (C flipped twice A's share for the same KL); no downstream-accuracy claim (no arm ran the 710 prompts); no training-seed variability (each arm ran once); no general ranking of dither against a higher learning rate (C and D differ in both initialization and rate, and one rate was tried). The start is cross-grid (`B1-600` was trained on B1's symmetric `g=64` grid); `#21B2` step 250 is kept for a same-grid test. Stochastic rounding is unbiased for a frozen displacement in the first step only, and Arm C is not stochastic rounding during training.
- **Warning — billing lag.** The preflight read `$0.3050` two minutes after it ended and settled at `$0.4696`, so the 100-step run was gated at `$6.1146` instead of `$6.2792`. Its actual cost fit; its 19-minute timeout would not have (`$8.08` worst case against the `$8.00` cap). Gates should wait for the report to settle or add about `$0.17` per detached H200 leg.
- **Spend and state:** gross `#21Q` Modal **`$7.6222`** across 8 apps (`$0.2278` under the `$7.85` abort, `$0.3778` under the `$8.00` cap), Hugging Face `$0.00`, reserves untouched, `modal container list` empty, all four `runs/qep_21q/*/checkpoint-100` on the Volume.
- **Open:** the Arm D probe needs about `$0.30` of new Modal authorization.
- **Transcripts:** `logs/21q/trajectory_record.json` (`67aac0e9-b0be-406a-a00e-2044cb5c9927`, `0` secret regex hits) for Stage 0 and Stage 1; Arm D and the closure are in the Claude Code session recorded in `logs/21_handoff/neon_trajectory_manifest.json`.

## 2026-12-06 — Prompts #22A, #22E and #22F (Claude Code): integration audit and archival, SFT header masking, deployment benchmark and strong controls

- **Timestamp / commits:** 2026-12-06, about 20:30Z to 23:15Z, on `work`. `00c3510e` (merge `work-21b2`), `193f1f10` (recipe registered in two test inventories), `f5f47c7a` (`#22E`), `5cacbcd8` (`#22F` code), `67ce565b` (merge `work-21q`), `0262e2be` (guard-test allowlist), `5ce3e7ab` and this commit (run log). Arm D's code is `596b640a` on `work-21q`. No `Co-Authored-By` trailer on any of them. Pushed to `origin/work` only.
- **Files changed:** `scripts/edgethink/train_sft.py`, `scripts/edgethink/deploy_bench_22f.py` (new), `scripts/edgethink/score_bench_22f.py` (new), `tests/edgethink/test_prompt22e_sft_header_masking.py` (new), `tests/edgethink/test_deploy_bench_22f.py` (new), `tests/edgethink/test_modal_train_eval.py`, `tests/edgethink/test_training_launchers.py`, `tests/edgethink/test_mixed_precision.py`, `docs/RUN_LOG.md`, plus the files the two merges brought in. Protected files (`halo/`, `quantization/{ste,fixed_clip,affine_ste}.py`, `AGENTS.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore`, `competition/submission.yaml`, `docs/preregistration.md`) untouched; sealed `reference/` not read.

### #22A — audit, archival and integration
- **Archival before any merge:** `logs/21b2/` (37 files, 25,801,773 bytes, source commit `956620b2`) and `logs/21q/` (25 files, 716,302 bytes, source commit `596b640a`) copied from their worktrees into `logs/` here, each with an `ARTIFACT_SHA256_MANIFEST.json` (SHA-256 and byte count of every copy equal to its source; the tracked source and test files hashed at the commit), and synced to the bucket under `archives/21b2/` and `archives/21q/`. Both stay untracked. The two worktrees now hold nothing else but caches and one job-input staging folder; they were not removed.
- **Merges:** `work-21b2` then `work-21q` into `work`, no conflicts, `docs/RUN_LOG.md` edited on `work` only.
- **Arm D and the closure of `#21Q`:** in the `#21Q` entry above.
- **Trajectory manifest (local):** `logs/21_handoff/neon_trajectory_manifest.json` gains `#21B2`, `#21Q` and this Claude Code session (`24cc77ff-71b1-48ef-b4b7-87f31ffd1e70`); a token-pattern count over the three transcripts found 0 hits.

### #22E — opt-in header masking for the SFT launcher (CPU only; `#21E` stays held)
- `edgethink: mask_assistant_header: true` in an SFT recipe makes `train_sft.py` wrap Halo's `_flat_text_collator` result in `HeaderMaskingCollator`, so the three tokens of the assistant turn header (`[105, 4368, 107]`) carry no loss. It refuses a recipe that does not mask completions, dataloader workers, a tokenizer whose header ids differ and a base collator other than `DataCollatorForCompletionOnlyLM`, and the run fails unless every span checked had its header masked. No shipped recipe opts in.
- `python -m pytest tests/edgethink/test_prompt22e_sft_header_masking.py -v`: **8 passed** (an AST contract on Halo's `scripts/training/sft.py`, an end-to-end stand-in script with 4 spans and 12 masked tokens, the refusals, the report's exit code).
- **Not run:** the spec's two-step GPU smoke. No `#21E` budget is authorized; the 30-trace manual audit and the auditor decision are Johann's.

### #22F — deployment benchmark and strong controls (`#21F`)
- **Code and tests:** `deploy_bench_22f.py` (targets, dispatch gate, grid recovery from the snapped export, packing, warmed streaming trials, frozen manifests, job runner with a per-part time reserve and a staging guard), `score_bench_22f.py` (workstation grading with the locked grader). `python -m pytest tests/edgethink/test_deploy_bench_22f.py tests/edgethink/test_prompt21c3_combined.py -v`: **53 passed**. Frozen request files: seed 0 `138ca5da...2eb7`, seed 1 `2d2db1b2...9b31`, seed 2 `d14ec035...add5`, concise `dac1064a...5349`; serving set `f504398d...6c2f` (the first 64 `dev_math` rows of seed 0).
- **Commands:** `python scripts/edgethink/deploy_bench_22f.py freeze`; `python scripts/edgethink/deploy_bench_22f.py submit --job {hybrid,quasar,stock_controls,bf16_anchors,hybrid_int4} --bucket johannn05/edgethink-runs --submit`; `... submit --job seeds --target arm_b_mixed_w3w4_ple_int8 --bucket johannn05/edgethink-runs --submit`; scoring with `combined_deploy_21c3.py score-710`, `concise_baseline.py score` and `score_bench_22f.py {serving,lengths}`. All six jobs `COMPLETED`, every part of every job ran (none skipped for time), 0 failed requests.
- **Results, seed 0 on the frozen 710 prompts, unmodified `halo:vllm-0.32.0-1.3.0`, one RTX PRO 6000 (full tables, intervals and length distributions in `logs/22f/SUMMARY.md`):**

  | Target | Resident weights | `dev_math` strict / relaxed | Boxed | Tokens per correct (strict) | MMLU-Pro | IFEval | BFCL | `c=1` decode ms/token | `c=32` tokens/s | `c=32` GPU-s per correct (strict / relaxed) |
  |---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
  | Hybrid Arm B (Humming W3 + Marlin W4) + INT8 PLE | 7.19 GiB | 56.67% / 57.33% | 95.3% | 6,287 | 60.42% | 85.00% | 88.12% | 4.632 ± 0.010 | 2,674 ± 79 | 2.05 / 2.01 |
  | Hybrid Arm B + INT4 PLE | 5.88 GiB | 54.00% / 54.67% | 91.3% | 7,043 | 64.58% | 81.25% | 86.25% | — | — | — |
  | Arm B Marlin + INT8 PLE (fallback; quality from `#21C3`) | 7.49 GiB | 59.33% / 59.33% | 95.3% | 5,946 | 64.58% | 80.00% | 86.25% | 4.763 ± 0.002 | 2,651 ± 64 | 2.14 / 2.14 |
  | Stock W4 Marlin + INT8 PLE | 7.49 GiB | 42.67% / 55.33% | 74.7% | 8,345 | 64.58% | 78.12% | 87.50% | 4.745 ± 0.030 | 2,783 ± 211 | 2.51 / 1.99 |
  | Stock W4 Marlin + INT4 PLE | 6.18 GiB | 42.00% / 58.00% | 73.3% | 8,537 | 66.25% | 82.50% | 89.38% | — | — | — |
  | QUASAR W4A16 `g=64` | 10.07 GiB | 52.67% / 55.33% | 86.0% | 6,586 | 63.33% | 81.25% | 87.50% | 4.779 ± 0.006 | 2,651 ± 48 | 2.32 / 2.24 |
  | Stock BF16 | 15.36 GiB | 46.67% / 56.67% | 75.3% | 7,379 | 67.50% | 80.00% | 83.75% | 8.522 ± 0.023 | 1,613 ± 37 | 3.83 / 3.38 |
  | Stock BF16, concise prompt (`dev_math` only) | 15.36 GiB | 56.00% / — | 88.0% | 5,425 | — | — | — | — | 1,496 ± 43 | 3.07 / 2.99 |

- **Hybrid, three seeds:** `dev_math` **54.4 ± 2.0% strict, 56.0 ± 1.2% relaxed**, 91.3% boxed, pooled tokens per correct 6,719 strict / 6,533 relaxed, MMLU-Pro 60.8 ± 1.9%, IFEval 83.5 ± 1.3%, BFCL 86.7 ± 1.3%; 13 duplicate-header rows, 1 stutter and 1 collapsed completion in 2,130. Against the same codes served as BF16 (three seeds, paired): strict `+1.8 [-1.8, +5.3]` pp, relaxed `+2.4 [-0.9, +5.8]`, MMLU-Pro `-2.2 [-5.3, +0.8]`, IFEval `+0.8 [-1.7, +3.5]`, BFCL `-0.4 [-1.2, +0.4]`: no detected loss from packing.
- **Stage 3 gate:** the hybrid passes (RPC clean, 0 non-finite, 258/258 exact with decoder `8a09f230...bbdd`, 7.19 GiB against a 7.30 limit, `c=1` decode 2.7% faster than the fallback and `c=32` throughput not distinguishable, every seed-0 quality interval against the fallback includes zero, 0 stutters and 0 collapses on seed 0). It advances as the leading candidate; Arm B Marlin + INT8 PLE stays the verified fallback. The fallback has no seeds 1 and 2 of its own.
- **Against stock W4 + INT8 PLE (independently trained, a Pareto comparison):** 0.30 GiB less, strict `+14.0 [+6.7, +22.0]` pp, boxed `+20.7 [+12.7, +28.7]`, IFEval `+6.9 [+1.2, +12.5]`, 2,058 fewer tokens per strict-correct answer. Relaxed accuracy is not different (`+2.0 [-4.7, +8.7]`), relaxed GPU-seconds per correct are equal, MMLU-Pro is 4.2 pp lower (`[-10.0, +1.7]`). The edge is format compliance, not more correct mathematics.
- **Warning — a seed does not pin a run.** Stock BF16 on the same request file, image, revision and server settings scored 46.67% strict here against 54.67% on 2026-12-04 (`-8.0 [-15.3, -0.7]`; 132 of 710 completions identical). Single-seed gaps under about 8 pp on `dev_math` are not evidence. Every comparison in this entry uses the matched run of this session.
- **Not run — `Arm B-350 -> affine W3 (5c_nosmooth)` anchor.** Staging the 15.9 GB master beside 66.98 GB would peak near 82.9 GB, over the 82.5 GB guard; the job's check refuses it. It needs about 0.45 GB freed in the bucket or a Modal CPU pack that stages only the packed checkpoint. Its `$2.00` is unspent.
- **Disclosures:** no 8 GB claim (the figures are resident weights; the KV cache was about 70 GiB and peak allocation about 82 GiB at `gpu_memory_utilization=0.85`); Blackwell `sm_120` only; the stock W4 control is plain round-to-nearest (`g=64`, symmetric, no calibration, decoder `d4e935b2...7086`); `c=1` trials use 4 prompts, so their GPU-seconds per correct are not informative; `c=8` not run; the two INT4-PLE targets were not put through the serving benchmark; `score_bench_22f.py` is a third file beyond the two the spec named.
- **Spend:** Hugging Face **`$6.27`** for 8,208 GPU-seconds by the jobs' own records (core `$5.62` of `$12.00`, seed confirmation `$0.65` of `$3.50`; the account's bill was not read). Modal **`$0.00`** of `$2.00` for `#21F`: nothing was staged from the Volume. Bucket 66.98 GB, 0 `tmp_*` files, no multi-GB staging, no checkpoint deleted. `hf jobs ps` and `modal container list` empty; `$30` Modal and `$20` HF reserves untouched.
- **Artifacts:** `logs/22f/{SUMMARY.md,benchmark_report.json,serving_bench.json,paired_contrasts.json,three_seed_hybrid.json,cleanup_manifest.json,frozen_*_manifest.json,scores/}` (local, copied to the bucket under `archives/22f/`); raw job outputs in the bucket under `deploy_22f/`.

### Regression and compliance
- `python -m pytest <31 files> -v -p no:cacheprovider` then `<30 files>`, piped to `logs/latest.log`, at `67ce565b`: half 1 **558 passed, 1 failed**; half 2 **424 passed, 2 skipped**. The failure was `test_mixed_precision.py::test_the_locked_grid_is_not_what_this_helper_changes`: the merged `pregate_21b2.py`, `train_qad_21b2.py` and `qep_21q.py` import hashing, suffix and snap-error helpers from `quantization.mixed_precision` and were not in the test's list of scripts allowed to. They are now (`0262e2be`; none of them plans or assigns bit widths); the file re-ran at **40 passed**, which makes **983 passed, 2 skipped, 0 failed**.
- `python scripts/edgethink/gate12_probe.py check-env`: 13 passed, 1 failed (`whitehalo_1_3_0`, not installed on the workstation, as before), 1 skipped (no GPU).
- **Open blockers:** the Arm D KL probe (about `$0.30` of new Modal authorization); the affine-W3 anchor (bucket headroom); `#21E` (held). The competition's `AGENTS.md` gives the submission cutoff as 10 December, 11:59 PM CET.

## 2026-12-07 — Autonomous directive of 2026-12-06: Wave 1 (1A, 1B, 1C), native fixed-affine SFT with CPDI, and prep for ECN, conventional W4 and the sentinel

*Commits `7854ac27`, `f6f3417e`, `d5575bf5` and the commit that carries this entry, on `work` from `e70f71b8`. Session start: setup checks pass (`origin` private, `base_commit` `e4048dd7...af9f` an ancestor of the tip and of `HEAD`, track `ft-gemma`, acknowledgment on file). The `competition` tip (`4a6c0a60`) changes the cutoff to **Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC)** in `AGENTS.md`, `README.md`, `setup.sh` and the manifest comment; the tip was not merged and `base_commit` is unchanged.*

### 1A — `#21Q` closed with the two-endpoint probe
- **Command:** `python -m modal run scripts/edgethink/modal_qep_21q.py --job probe-arm-d --run-id arm_d_probe_21q --gross-spend-usd 7.6222`, after raising `QEP_GROSS_HARD_CAP_USD` to `8.50` and `QEP_OPERATIONAL_ABORT_USD` to `8.40` (`tests/edgethink/test_prompt21q_qep.py`: 14 passed). Settled gross before launch `$7.6222` (billing report, 8 apps); the gate printed a timeout worst case of `$8.0668`. Then `python scripts/edgethink/qep_21q.py merge-probe --archived logs/21q/qep_probe_arms.json --incremental logs/21q/qep_probe_arm_d.json --out logs/21q/qep_probe_four_arm.json`, which reproduced every archived Stage-1 comparison.
- **Result (32 rows, 52,021 tokens, same teacher and scoring code):** `step0_centered` `KL(pT||pQ) = KL(pT||pM) = 0.10320`, `KL(pM||pQ) = 0.0`, per-row difference from the archived step-0 pass `0.0`. Arm D step 100: `KL(pT||pQ) 0.09108`, `KL(pT||pM) 7.94847` (`77.0x` its start; Arm B `19.3x`), `KL(pM||pQ) 17.67006`, `top1_T 92.43%`. Restoration ratio `42.10%`, `95% CI [39.01%, 44.98%]`. Paired bootstrap on `KL(pT||pQ)` (10,000 draws, two-sided `p < 2e-4` each): `D - A +0.01655 [+0.01383, +0.02075]`, `D - C +0.01646 [+0.01380, +0.02052]`, `D - B -0.01203 [-0.01577, -0.00958]`, `D - step0 -0.01212 [-0.01591, -0.00961]`.
- **Limits, unchanged:** one training seed per arm; intervals resample rows with the checkpoints fixed; Arm C and Arm D differ in initialization and learning rate; no claim that the dithered start beats the original master or every higher-rate centered schedule; KL only, no reasoning evaluation.
- **Artifacts:** `logs/21q/qep_probe_arm_d.json` (`d39cdc1a9094099fa63e681f5d1931bc0b5aecfa9bd7b4b7f77f77c02fea3846`), `logs/21q/qep_probe_four_arm.json` (`29f7f8dc42894448d7e2246e390d1baf4dc51515cedf8623c0ba88ac48213f70`), `logs/21q/SUMMARY.md` Section 4.3. **Open:** the probe's settled cost (its hour was not in the billing report when this was written).

### 1B — uniform-W3 anchor (`pregate_21b2_arm_b_350_5c_nosmooth`), seed 0
- **Code and tests:** `scripts/edgethink/modal_pack_22f.py` (Modal CPU pack), an anchor target and prepacked job step in `deploy_bench_22f.py`, `tests/edgethink/test_anchor_w3_22f.py` (9 tests).
- **Pack:** inputs `75506cea...e916` (export), `fa79702f...efa7` (affine params) and digest `785d7c7e...bbf6` match the records. 258/258 linears on grid, exact dequantization, scales and zero points byte-equal to the calibrated ones, 3.59375 bpw. Durable copy: Volume `/mnt/halo/checkpoints/packed_22f_arm_b_affine_w3_ple_int8`, `model.safetensors` `58372df6d7079e6615b09bac7f1b7c3f1bf38bbdee85f6aecf106f31405a52ef` (7,075,175,364 bytes), `SHA256SUMS` checked on the Volume. The directory also holds the source export's `edgethink_quantizer.json`, `pinned_sha256.txt` and `trainer_state.json`, which describe the BF16 export.
- **Served (unmodified `halo:vllm-0.32.0-1.3.0`, one RTX PRO 6000):** all fused decoder linears on `HummingLinearKernel`, INT8 PLE, **7.17 GiB** resident weights, KV cache 69.9 GiB.

  | Seed 0 | Anchor W3 + INT8 PLE | Hybrid Arm B + INT8 PLE | Anchor minus hybrid `[95% CI]` |
  |---|---:|---:|---|
  | `dev_math` strict / relaxed | 54.00% / 54.00% | 56.67% / 57.33% | `-2.7 [-9.3, +4.0]` / `-3.3 [-10.0, +3.3]` |
  | Boxed | 87.3% | 95.3% | `-8.0 [-13.3, -2.7]` |
  | Mean tokens / tokens per correct (strict) | 3,950 / 7,314 | 3,563 / 6,287 | `+387 [+88, +679]` / `+1,027 [-19, +2,219]` |
  | Truncated | 11.3% | 4.0% | |
  | MMLU-Pro / IFEval / BFCL | 59.58% / 83.75% / 88.75% | 60.42% / 85.00% / 88.12% | `-0.8 [-7.5, +5.8]` / `-1.25 [-6.9, +4.4]` / `+0.6 [-3.1, +4.4]` |
  | `c=1` decode ms/token | 4.685 ± 0.034 | 4.632 ± 0.010 | |
  | `c=32` tokens/s | 2,625 ± 90 | 2,674 ± 79 | |
  | `c=32` GPU-s per correct (strict / relaxed) | 2.357 ± 0.144 / 2.333 ± 0.104 | 2.052 ± 0.181 / 2.015 ± 0.150 | |

  Against stock W4 + INT8 PLE (seed 0): strict `+11.3 [+2.7, +20.0]`, relaxed `-1.3 [-9.3, +6.7]`, boxed `+12.7 [+4.0, +21.3]`. 2 duplicate-header rows, 0 stutters, 0 collapsed.
- **Bucket:** 67.00 GB before, about 74.1 GB at the peak, 67.10 GB after; `tmp_22f/` emptied after the Volume copy was hash-checked and the results were on disk. No tarball or checkpoint deleted. The listing shows 33 tarball-like files against the 31 named in the directive; no earlier per-file listing exists to reconcile the count.

### 1C — three inference seeds per baseline (frozen queues `138ca5da...2eb7`, `2d2db1b2...9b31`, `d14ec035...add5`)
- **Seed-0 manifest gate:** the request files that the seed-0 jobs of Arm B Marlin + INT8 PLE (`#21C3`, `6b148b56dccc34da94554cb2`), stock W4 + INT8 PLE and stock BF16 read are byte-identical to the frozen seed-0 file; 710 completions in queue order with the pinned prompt-token counts. No seed-0 rerun was needed. Completions do not store prompts or seeds, so identity rests on the request-file hash and token counts (`logs/22f/seed0_queue_gate_baselines.json`).
- **Command:** `python -u scripts/edgethink/deploy_bench_22f.py submit --job seeds --target arm_b_marlin_ple_int8 --target stock_w4_marlin_ple_int8 --target stock_bf16 --run-tag seeds_baselines --allow-dirty --bucket johannn05/edgethink-runs --submit`; scoring with `score_bench_22f.py {queue-gate,pool}`.

  | Mean ± SD, three seeds | Strict | Relaxed | Boxed | Pooled tokens per correct (strict / relaxed) | MMLU-Pro | IFEval | BFCL |
  |---|---:|---:|---:|---|---:|---:|---:|
  | Hybrid Arm B + INT8 PLE | 54.4 ± 2.0 | 56.0 ± 1.2 | 91.3 ± 3.5 | 6,719 / 6,533 | 60.8 ± 1.9 | 83.5 ± 1.3 | 86.7 ± 1.3 |
  | Arm B Marlin + INT8 PLE | 57.3 ± 1.8 | 57.8 ± 1.4 | 94.4 ± 1.0 | 6,195 / 6,148 | 62.1 ± 2.3 | 82.1 ± 1.8 | 86.3 ± 1.3 |
  | Stock W4 + INT8 PLE | 39.6 ± 3.8 | 53.6 ± 4.3 | 69.3 ± 4.7 | 9,073 / 6,701 | 65.1 ± 1.0 | 80.8 ± 2.4 | 87.5 ± 1.9 |
  | Stock BF16 | 51.1 ± 5.1 | 60.0 ± 4.7 | 77.1 ± 1.7 | 6,720 / 5,724 | 69.3 ± 1.6 | 81.5 ± 1.6 | 80.8 ± 2.6 |

  | Paired, seed-averaged per problem (pp, `95% CI`) | Strict | Relaxed | Boxed | Tokens per correct (strict) | MMLU-Pro | IFEval | BFCL |
  |---|---|---|---|---|---|---|---|
  | Hybrid minus Arm B Marlin | `-2.9 [-6.4, +0.7]` | `-1.8 [-4.9, +1.3]` | `-3.1 [-5.8, -0.7]` | `+524 [+82, +1,055]` | `-1.2 [-4.3, +1.8]` | `+1.5 [-1.2, +4.2]` | `+0.4 [0.0, +1.0]` |
  | Hybrid minus stock W4 | `+14.9 [+9.3, +20.7]` | `+2.4 [-1.6, +6.7]` | `+22.0 [+16.4, +27.8]` | `-2,354 [-3,806, -1,230]` | `-4.3 [-8.1, -0.6]` | `+2.7 [-1.5, +6.9]` | `-0.8 [-3.1, +1.3]` |
  | Hybrid minus stock BF16 | `+3.3 [-1.3, +8.2]` | `-4.0 [-8.4, +0.2]` | `+14.2 [+9.6, +19.1]` | `-0 [-708, +695]` | `-8.5 [-12.2, -4.7]` | `+2.1 [-2.3, +6.5]` | `+5.8 [+2.5, +9.2]` |
  | Arm B Marlin minus stock BF16 | `+6.2 [+1.1, +11.3]` | `-2.2 [-6.7, +2.2]` | `+17.3 [+12.7, +22.2]` | `-524 [-1,305, +162]` | `-7.2 [-11.0, -3.5]` | `+0.6 [-3.5, +4.6]` | `+5.4 [+2.1, +8.8]` |
  | Stock W4 minus stock BF16 | `-11.6 [-16.0, -7.1]` | `-6.4 [-10.2, -2.9]` | `-7.8 [-12.7, -2.9]` | `+2,353 [+1,422, +3,634]` | `-4.2 [-8.1, -0.6]` | `-0.6 [-4.2, +2.9]` | `+6.7 [+3.5, +10.0]` |

- **What three seeds change.** (1) The hybrid and the Marlin fallback serve the same codes, yet the hybrid is lower on boxed validity and higher on tokens per strict-correct answer with intervals that exclude zero; the seed-0 Stage 3 gate had these as "tracking". Strict and relaxed accuracy do not differ detectably. (2) The hybrid's seed-0 strict lead over stock BF16 (`+10.0`) is `+3.3` with an interval that includes zero; its MMLU-Pro deficit is `-8.5 [-12.2, -4.7]`. (3) Stock W4 is below stock BF16 on strict, relaxed, boxed and MMLU-Pro.
- **Reading rules kept:** the SDs are reruns of fixed checkpoints, not training replications; an interval that includes zero is not equivalence; stock BF16's spread (SD 5.1 on strict) is not a noise floor for other targets (Arm B Marlin: 1.8). Concise BF16 seeds 1-2 were not run: the frozen manifest has no concise seed-1/2 request files and a second job could have passed the workstream's `$3.00`.

### Prompt 23 — native fixed-affine SFT with `orig`, `centered` and `cpdi` masters
- **Code and tests:** `scripts/edgethink/affine_sft.py`, `modal_affine_sft_23.py` (app `edgethink-23-cpdi`), an opt-in `edgethink.affine_sft` block in `train_sft.py`, recipes `configs/edgethink/recipes/affine_sft_23_{orig,centered,cpdi}.yaml`, `tests/edgethink/test_prompt23_affine_sft_cpdi.py` (33 tests: step-0 code identity across arms, grid-buffer invariance, header masking, packed-only reconstruction with a loud failure when a master is reachable, dither determinism independent of the training RNG, CPU step-1 loss and gradient bit-equality, default-off equivalence). Zero `halo/` edits; `quantization/affine_ste.py` reused unchanged.
- **Design:** every arm loads the stock snapshot `4ecc2ba6...` for all non-decoder tensors (BF16 PLE) and must deploy `785d7c7e...bbf6` at step 0. `orig` reads the Arm B-350 master and its calibrated grid; `centered` and `cpdi` read only the packed checkpoint `58372df6...52ef` (int3 codes, scales, zero points) and refuse to start where a continuous decoder path exists. One 350-step cosine schedule, intermediate checkpoint at step 125, `lr 2.5e-6`, `bs 2 x ga 4`, `seed 42`, `weight_decay 0`, `HeaderMaskingCollator` on, `shortest_natural_sft`.
- **Smoke (`ap-6teW799fR8yp3uDGAJR9O8`, arm `cpdi`, 5 steps, 199.4 s, main Volume with the isolation check off):** losses `0.470, 0.530, 0.691, 0.541, 0.365`; grad norms `2.36-2.78`; 258/258 scales and zero points unchanged live and in the saved file; 0 buffer or non-decoder gradients; peak 89.24 GB reserved; `18.7, 7.6, 5.1, 4.4, 4.0` s per step; checkpoint read back with the live digest; 206,510 of 3.89 B codes flipped, none by two bins; 42 of 42 header spans masked. **Not exercised on a GPU before the sweep:** `orig`, `centered`, a trainer resume.

### CPDI sweep: decisions recorded before any arm is launched
- **Start checkpoint:** `pregate_21b2_arm_b_350_5c_nosmooth`. It serves stably (710 of 710, 0 stutters, 0 collapsed) and has headroom against the hybrid on boxed validity (`-8.0 pp`) and length (`+387` tokens). `#21B2` step 250 is not needed.
- **What the anchor already shows about the frontier:** uniform W3 is 0.02 GiB under the hybrid (7.17 against 7.19) and not faster at `c=32`. It can displace the hybrid only on quality.
- **Flagship advancement margins for a uniform-W3 arm at step 350** (seed 0 first; seeds 1-2 only for an arm that clears seed 0): against the hybrid's three-seed means, `dev_math` strict `>= 54.4%`, relaxed `>= 56.0%`, boxed `>= 91.3%`, pooled tokens per strict-correct `<= 6,719`; no paired three-seed difference against the hybrid on MMLU-Pro, IFEval or BFCL whose interval lies wholly below zero; `c=32` GPU-seconds per strict-correct `<= 2.05`; native Humming dispatch and exact 258/258 reconstruction. Anything less leaves the hybrid and the Marlin fallback where they are.
- **CPDI against `orig`:** reported as a paired difference. "Matches" is claimed only if the three-seed 95% interval for strict accuracy lies inside `±5 pp`; otherwise the wording is "no difference detected" or the measured difference.
- **Intermediate gate (step 125, seed 0, behavior on the 710 prompts):** an arm is "clearly failing" at strict `< 46.0%`, boxed `< 77.3%`, or `>= 1%` stuttering or collapsed completions. **Deviation from the directive, stated in advance:** the 225 steps after step 125 take about 16 minutes, less than a pack, a bucket copy and a queued evaluation, and a stop-and-resume costs a model reload per arm with a resume path not yet run on a GPU. All three arms therefore run the one 350-step schedule to the end, the step-125 checkpoints are evaluated in parallel, and an arm stops early only on a training failure (non-finite loss or the `0.25` eval-loss jump abort). Matched horizons are kept.
- **Isolation:** `centered` and `cpdi` run on a separate Volume (`edgethink-public-23`) that holds only the stock snapshot, the dataset and the packed checkpoint.
- **Budget:** estimated `$3.45` per arm, `$4.38` at the 45-minute timeout; three arms `$13.1` worst case, plus the `$0.51` smoke and packing and copies for six checkpoints. The `$5.50` line is extended, as the directive allows, by same-grid QEP's `$6.00` and then independent QEP's `$2.50`; both optional Modal QEP runs are dropped. ECN's `$11.00` and the `$9.00` final-validation share are untouched.

### Prep with no spend: ECN auditor, conventional W4, sentinel
- **ECN:** `logs/20a/ecn_manual_audit_30.md` holds **0 of 30 human verdicts**; `ecn_audit.py run --submit` refuses until they are filled. Auditor `openai/gpt-oss-120b` @ `b5c939de...70f8a` (Apache-2.0, 131,072-token context, 65.25 GB), fallback `Qwen/Qwen3-32B` @ `9216db57...c137`; JSON by prompt with strict parsing, abstention on anything else. Gate frozen in code (protocol `a1242293...fd44e`): precision on accepted cuts `>= 0.90`, no false accept in Stratum C, at least 5 accepted cuts and recall `>= 0.50` of the human-sufficient traces. Not verified: that the model loads in `halo:vllm-0.32.0-1.3.0` on `sm_120`. Worst case `$5.28` of `$5.50`. Files: `ecn_audit.py`, `ecn_audit_job.py`, `hf_jobs_bundle.py`, `test_prompt23_ecn_audit.py`.
- **Conventional W4 (HF `h200`, `$5.00/h`, `halo:hopper-1.3.0`):** `conventional_w4_23.py`, `configs/edgethink/controls/sft_stock_w4_23_shortest_natural.yaml`, `configs/edgethink/exploratory/conventional_w4_g64.json`, `test_conventional_w4_23.py`. Stock start, symmetric per-group absmax W4 `g=64` on 258 linears, every training key equal to the `affine_sft_23` arms except paths and `save_steps`. Not matched: start and lineage, grid, provider. Stages about 7.9 GB (decoder masters only). Worst case `$6.64` of `$7.00`. Dry-run only so far.
- **Sentinel:** `depth_breadth_sentinel_23.py`, `test_depth_breadth_sentinel_23.py`. 16,000 generated tokens per problem in every arm (K=1 at 16,000, K=2 at 8,000, K=4 at 4,000); on the hybrid's 450 earlier `dev_math` completions a 4,000 cap cuts 21.2% of strict-correct traces and 8,000 cuts none. Plurality over normalized boxed answers without gold, ties to the earliest sample, every sample counted in cost. **Design note:** the hybrid and the Marlin fallback serve identical codes, so the second condition will be the uniform-W3 anchor against Arm B Marlin (same master, different numerical precision). Worst case `$3.67` of `$4.50`. Dry-run only so far.

### Spend and state
- **Modal, this directive:** `$0.2454` settled (1B) plus bounds of `<= $0.44` (1A probe) and `~$0.51` (smoke), neither posted when written. Wave 1 Modal `<= $0.69` of `$1.65`.
- **Hugging Face, this directive:** about `$2.71` from the jobs' own run times (1B `~$0.92`, 1C `$1.79`) of the `$5.20` Wave 1 line; the account bill was not read.
- **Bucket:** 67.11 GB. `$30` Modal and `$20` HF reserves untouched. No unique artifact deleted.
- **Tests:** `python -m pytest tests/edgethink/ -q -p no:cacheprovider 2>&1 | tee logs/latest.log`: **1127 passed, 2 skipped, 2 warnings in 366.59s (0:06:06)** (the 33 tests of `test_prompt23_affine_sft_cpdi.py` rerun after the staging fix below: 33 passed). `ruff` is not installed on the workstation and was not run.
- **Blockers:** the 30 human ECN verdicts. Nothing else.
- **Staging fix before the sweep:** the first `--job stage-public` (Volume `edgethink-public-23`, `ap-r0BcwuQWKF1wjb0SBFN4cb`) copied the stock snapshot as links into a cache that Volume does not hold (67 KB). `stage_public_commands` now copies the snapshot with `cp -rL` and fails on any dangling link; the rerun to `edgethink-public-23b` holds a 15 GB snapshot, the 21 MB dataset and the packed checkpoint (`58372df6...52ef` re-hashed there). The first Volume is unused.

## 2026-12-07 — Prompt 23 CPDI reasoning sweep: training, packing and seed-0 behavior

*Commits `edf1d153` and the commit that carries this entry. Pre-launch record (start checkpoint, flagship margins, step-125 thresholds, the run-to-350 deviation, isolation and budget) is in the previous entry, committed and pushed at `cbd0cd0e` before any arm started.*

- **Commands:** `python -m modal run scripts/edgethink/modal_affine_sft_23.py --job train-arm --arm orig --run-id sweep23_orig`; the same with `--arm centered` / `--arm cpdi` and `EDGETHINK_PUBLIC_VOLUME=edgethink-public-23b` (no `--shared-volume`: the two public-only arms ran on a Volume that holds the stock snapshot, the dataset and the packed anchor only, with their isolation check on). Packing: `modal_pack_22f.py --job sweep-pack` per Volume; evaluation: `deploy_bench_22f.py submit --job {sweep_full,sweep_gate} --target <t> --run-tag <t> --packed-sha256 ... --decoder-sha256 ...`, one staged checkpoint at a time; scoring with `combined_deploy_21c3.py score-710`, `score_bench_22f.py serving` and `score_bench_22f.py pool`.
- **Parity:** all three arms deployed `785d7c7e...bbf6` at step 0, held the same non-decoder digest (`0ad0808c...`), and logged equal step-0 eval loss (`0.45257`) and step-1 loss, grad norm and supervised tokens (`0.4704`, `2.359`, `7,289`). Step-1 gradient digests differ on the GPU (L2 norms `1.00328`, `1.00317`, `1.00325`). 3,898 of 3,898 assistant headers masked in each arm.

  | Arm | Eval loss 0 / 125 / 350 (`150`) | Code flips at 125 / 350 | Layers with a flip at 350 | Flips of 2+ bins | Deployed decoder at 125 / 350 |
  |---|---|---|---:|---:|---|
  | `orig` | 0.4526 / 0.4200 / 0.4131 | 0.166% / 0.228% | 258 | 0 | `57f20654...` / `29b6eaf3...` |
  | `centered` | 0.4526 / 0.4525 / 0.4525 | 737 / 2,526 codes | 4 | 10 | `e4e58ba9...` / `1b81e7c3...` |
  | `cpdi` | 0.4526 / 0.4195 / 0.4119 | 0.332% / 0.457% | 258 | 0 | `0d36dd50...` / `1921f9f8...` |

  The 125 column gives the step-150 eval (no eval runs at 125). The `#21Q` pattern holds under reasoning SFT at `lr 2.5e-6`: a centered master on the public codes barely moves the served network, and the code-preserving dither recovers the original master's loss trajectory without the historical continuous decoder.
- **Packed checkpoints (`model.safetensors` SHA-256, on the Volume the arm trained on):** `orig`-350 `fca1023b7a07ff2ea2ee6631001bc1d24e346d4054abf4dfb6cd72b7521d9017`, `orig`-125 `170cff2b48e8f4479045b606dcaac6471cb66f630b0c18304826639408cadc70`, `cpdi`-350 `e2b33dbe06a8a29223cdee0192e07a4e7756c1f411689ab1ab7401478ec7d45f`, `cpdi`-125 `f41b380ad0a047062587d3cd8a86855855f2803d259022b8bcb56b727d88fb42`, `centered`-350 `4660edca27b952531ae0aa4476a8cd40124ab8928099515459aaa9c7be17f954`. `centered`-125 was not packed or evaluated: its codes differ from the evaluated anchor in 737 of 3.89 B.
- **Seed-0 behavior (710 frozen prompts, unmodified `halo:vllm-0.32.0-1.3.0`, one RTX PRO 6000):**

  | Target | Strict | Relaxed | Boxed | Truncated | Mean tokens | MMLU-Pro | IFEval | BFCL | Stutters / collapsed |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | Anchor (step 0) | 54.00% | 54.00% | 87.3% | 11.3% | 3,950 | 59.58% | 83.75% | 88.75% | 0 / 0 |
  | `orig`-125 | 52.67% | 54.00% | 90.0% | 7.3% | 3,846 | 57.50% | 83.75% | 87.50% | 0 / 0 |
  | `cpdi`-125 | 49.33% | 51.33% | 90.0% | 7.3% | 3,787 | 55.42% | 81.87% | 86.88% | 0 / 0 |
  | `orig`-350 | 50.00% | 52.67% | 84.7% | 10.7% | 4,047 | 59.17% | 83.75% | 88.12% | 0 / 0 |
  | `centered`-350 | 52.00% | 53.33% | 86.0% | 11.3% | 3,986 | 61.25% | 83.13% | 88.12% | 0 / 0 |
  | `cpdi`-350 | 52.67% | 53.33% | 85.3% | 10.7% | 3,878 | 59.58% | 85.00% | 88.12% | 0 / 0 |
  | Hybrid Arm B + INT8 PLE | 56.67% | 57.33% | 95.3% | 4.0% | 3,563 | 60.42% | 85.00% | 88.12% | 0 / 0 |

  | Paired, seed 0 (pp, `95% CI`, 10,000 draws) | Strict | Relaxed | Boxed | MMLU-Pro | IFEval | BFCL |
  |---|---|---|---|---|---|---|
  | `cpdi`-350 minus `orig`-350 | `+2.7 [-4.0, +9.3]` | `+0.7 [-6.0, +7.3]` | `+0.7 [-5.3, +6.7]` | `+0.4 [-5.4, +6.2]` | `+1.2 [-4.4, +6.9]` | `+0.0 [-3.1, +3.1]` |
  | `centered`-350 minus `orig`-350 | `+2.0 [-6.0, +10.0]` | `+0.7 [-6.7, +8.0]` | `+1.3 [-6.0, +8.7]` | `+2.1 [-4.2, +8.3]` | `-0.6 [-6.2, +5.0]` | `+0.0 [-2.5, +2.5]` |
  | `cpdi`-350 minus `centered`-350 | `+0.7 [-6.7, +8.0]` | `+0.0 [-7.3, +7.3]` | `-0.7 [-8.0, +6.7]` | `-1.7 [-7.5, +4.2]` | `+1.9 [-3.1, +6.9]` | `+0.0 [-3.8, +3.8]` |
  | `cpdi`-350 minus anchor | `-1.3 [-8.7, +6.0]` | `-0.7 [-8.0, +6.7]` | `-2.0 [-8.0, +4.0]` | `+0.0 [-5.8, +5.8]` | `+1.2 [-4.4, +6.9]` | `-0.6 [-3.8, +2.5]` |
  | `orig`-350 minus anchor | `-4.0 [-11.3, +3.3]` | `-1.3 [-8.7, +6.0]` | `-2.7 [-8.7, +3.3]` | `-0.4 [-6.7, +6.2]` | `+0.0 [-5.6, +5.6]` | `-0.6 [-3.1, +1.2]` |
  | `cpdi`-350 minus hybrid | `-4.0 [-10.7, +2.7]` | `-4.0 [-10.7, +2.7]` | `-10.0 [-15.3, -4.7]` | `-0.8 [-7.1, +5.4]` | `+0.0 [-4.4, +4.4]` | `+0.0 [-3.8, +3.8]` |
  | `cpdi`-125 minus `orig`-125 | `-3.3 [-9.3, +2.7]` | `-2.7 [-8.7, +3.3]` | `+0.0 [-4.7, +4.7]` | `-2.1 [-7.9, +3.8]` | `-1.9 [-7.5, +3.8]` | `-0.6 [-3.1, +1.9]` |

- **Serving at `c=32` (3 trials, mean ± SD):** `cpdi`-350 2,729 ± 77 tokens/s, decode 7.43 ms/token, 2.45 ± 0.18 GPU-s per strict-correct; `orig`-350 2,755 ± 24 tokens/s, 7.48 ms/token, 2.69 ± 0.20. Anchor 2,625 ± 90 and 2.36 ± 0.14; hybrid 2,674 ± 79 and 2.05 ± 0.18. `c=1` decode 4.65 ms/token for both.
- **Gates and decisions.**
  - Step 125: no arm is "clearly failing" (strict `>= 46.0%`, boxed `>= 77.3%`, 0 stutters and collapses in every run). As pre-registered, all arms had already run to 350.
  - Flagship: **uniform W3 does not advance.** No arm meets any margin (strict `>= 54.4%`: best 52.67%; boxed `>= 91.3%`: best 86.0% at 350; tokens per strict-correct `<= 6,719`; `c=32` GPU-s per correct `<= 2.05`: best 2.45). Hybrid Arm B + INT8 PLE stays the leading candidate and Arm B Marlin + INT8 PLE the fallback, with the three-seed caveats of 1C.
  - CPDI against `orig`: **no difference detected** on seed 0 (strict `+2.7 [-4.0, +9.3]`). The pre-registered "matches" wording needs a three-seed strict interval inside `±5 pp`; this one is wider and single-seed, so it is not claimed. Seeds 1-2 were not run: neither arm is a flagship candidate, so the extra `~$1.80` buys only a tighter null.
  - Reading: on this data, learning rate and horizon, 350 steps of reasoning SFT lowered held-out loss by 9% without moving the served model's behavior on the 710 prompts in any arm; every arm-minus-anchor interval includes zero. Whether a CPDI start from public codes matches the original master on behavior is therefore untested where it would matter (a recipe that moves behavior), not shown.
- **Spend:** Modal `$10.45` training + `~$0.38` packing and staging + `$0.33` smoke + `~$0.01` Volume staging = `~$11.17` against the `$14.00` reallocated line (same-grid and independent QEP dropped). Hugging Face `$2.92` (job run times at `$2.75/h`). Modal settled total for 2026-12-07 at 06:36Z: `$11.63` (includes 1A and 1B). Bucket 67.31 GB, `tmp_22f/` empty after each job; no unique artifact deleted.
- **Process notes:** the first `sweep_full` submit was refused before upload (sweep jobs need `--run-tag`); a local status-poll parse error left the driver waiting 37 minutes after `cpdi`-350 finished, with no extra billing. The pack-and-eval code was written by a subagent stopped by a usage limit and finished here; its tests pass in the full suite (1,154 passed, 2 skipped at `edf1d153`).
- **Open:** conventional W4 on HF H200 at the Monday 14:00 EST gate (ECN still blocked: 0 of 30 human verdicts); the depth-vs-breadth sentinel (second condition to change to the uniform-W3 anchor); final validation.

## 2026-12-07 — Depth-vs-breadth inference sentinel (precision x K)

*Commits `61913437` (design: second condition changed to the uniform-W3 anchor) and `c4ef3f82` (grading one sample index per locked-grader call).*

- **Design change, disclosed:** the specified pair (hybrid vs Arm B Marlin, both INT8 PLE) serves identical decoder codes, so the precision x K interaction would be null by construction. The run used Arm B-350 under two deployed quantizations instead: uniform affine W3 `g=32` (`arm_b_affine_w3_ple_int8`, packed `58372df6...52ef`, decoder `785d7c7e...bbf6`, both checked in the job) against Arm B Marlin (mixed W3/W4 `g=64`, packed in the job). They differ in grid as well as kernel and word width. Everything else as frozen: 16,000 generated tokens per problem in every arm (K=1 at 16,000, K=2 at 8,000, K=4 at 4,000), gold-free plurality over normalized boxed answers with ties to the earliest sample, every sample counted in cost, joint paired bootstrap (10,000) with Holm across K.
- **Job:** HF `6b1656f65f905d9800641d9a`, `rtx-pro-6000`, 3,487 s, **$2.66**, 1,800 requests, 0 failed; Modal staging `ap-26b822EDDDvUNl4yxI0d0A` (~$0.18-0.25 expected when settled). Bucket 67.31 GB before, 74.42 GB peak, 67.36 GB after; only the job's own `tmp_22f/` staging deleted. Tests 1,156 passed, 2 skipped.

  | `dev_math` (150) | Strict | Generated tokens | Truncated | Tokens per correct | Saturated GPU-s per correct |
  |---|---:|---:|---:|---:|---:|
  | W3 K=1 / 2 / 4 | 50.67% / 54.67% / 48.67% | 642k / 1,165k / 1,775k | 0.7% / 13.0% / 44.5% | 8,450 / 14,211 / 24,312 | 2.15 / 2.65 / 3.54 |
  | Marlin K=1 / 2 / 4 | 55.33% / 60.67% / 55.33% | 567k / 1,080k / 1,720k | 0.7% / 8.0% / 37.7% | 6,828 / 11,871 / 20,721 | 1.88 / 2.39 / 3.40 |

- **Decomposition (pp, 95% CI):** at K=4 the 4,000-token cap costs `-12.67 [-20.33, -5.0]` (W3) and `-12.17 [-18.0, -6.17]` (Marlin) and plurality voting recovers `+10.67 [+6.83, +14.83]` and `+12.17 [+8.17, +16.5]`; net `-2.0` and `0.0`, intervals include zero. At K=2 the vote gain is `+2.0 [-2.0, +6.0]` (W3) and `+5.33 [+2.0, +8.67]` (Marlin).
- **Interaction (W3 minus Marlin):** net `-1.33 [-11.33, +8.67]` at K=2 and `-2.0 [-12.0, +8.0]` at K=4, Holm-adjusted p = 1.0 at both. **No precision-dependent depth-vs-breadth effect detected**; the intervals span about ±10 pp, so this is not evidence of its absence. Under an equal 16k budget, spending it on parallel samples bought no net accuracy in either precision. One run, one inference seed; interactive latency measured on 12 problems per arm; relaxed scoring equals strict for a plurality pick by construction.

## 2026-12-07 — Wave A, part 1: state check, record corrections, ECN reference labels and three launches

*Commit `ec9ee70f` (code and tests) and the commit that carries this entry. Written at 09:38Z, with three Hugging Face jobs running.*

### State found
- `work` at `efc12302`, clean, equal to `origin/work`: the sentinel's scoring files were already committed (`c4ef3f82`, `efc12302`), so nothing of A1 was uncommitted. No Hugging Face job and no Modal task running. Bucket 67,354,694,368 bytes, `tmp_22f/` empty.
- **Rules at the tip of Halo's `competition` branch (`4a6c0a60`, 2026-12-06 20:14Z) differ from this copy's `AGENTS.md`:** the cutoff is Dec 13, 11:59 PM PT (Dec 14, 07:59 UTC), judging Dec 14-20, winners Dec 21; a `competition/relaxed_repeats.py` exists for optimization rows. The manifest template's keys are unchanged and `competition/submission.yaml` holds exactly them. The tip's rules are followed; `base_commit` is not moved.
- Spend read before launching: Hugging Face `$8.29` under this directive by job run times (eight jobs from 02:10Z on 2026-12-07, the sum of the rows above); Modal `$11.76` in the hourly report for 2026-12-07 (`edgethink-23-cpdi` `$10.80`, `edgethink-22f-pack` `$0.57`, `edgethink-21q-qep` `$0.21`, `edgethink-stage-bucket` `$0.19`). Left of the authorization: Hugging Face `$52.41`, Modal `$23.89`.

### A1. Sentinel record checked against its artifacts (no GPU)
- All six completion files were re-graded with the locked grader and `analyze` rerun: accuracy, tokens, truncation, tokens per correct, GPU-seconds per correct, the decomposition, the interaction intervals and both Holm p-values equal the entry above. Every accuracy is over 150 problems; a problem with no vote counts as wrong (W3 3 / 9 / 47, Marlin 4 / 10 / 29 at K=1/2/4). Selection reads only sample text: the last closed `\boxed{}` after the thinking channel through `normalize_math_answer` (string-level, not symbolic), a truncated or unboxed sample casts no vote and cannot be selected, ties go to the answer voted first.
- **Corrections to the entry above.** (1) "1,800 requests" is wrong: the job saved 2,100 saturated completions (1,050 per representation), plus 168 interactive and 300 warm-up requests that were not saved. (2) The ledger had no row for the job; added. (3) The in-job clock reads 3,480 s; 3,487 s is the billed run time.
- **What "vote gain" is.** `vote_gain` = plurality accuracy at K minus the mean accuracy of the K short samples; `cap_effect` = that mean minus K=1 accuracy; `net` is their sum. It is not a gain over sample 0. At K=2 no voting sample 0 was ever overruled: every switch to sample 1 (11 problems for W3, 4 for Marlin) happened because sample 0 was truncated or unboxed. Against sample 0 alone the K=2 change is `+4.0 pp` (W3, 6 gained, 0 lost) and `+2.0 pp` (Marlin, 3 gained, 0 lost); the reported `+2.0` and `+5.33` differ because sample 1 was stronger than sample 0 for W3 (82 against 76 correct) and weaker for Marlin (78 against 88). With two valid distinct answers the rule returns sample 0, so K=2 is a retry of an invalid first sample, not a vote. At K=4, 22 (W3) and 41 (Marlin) selections were not sample 0, of which 18 and 29 because sample 0 cast no vote.
- **Reading kept:** K=2 had the higher observed selected-answer accuracy in both representations (`net` `+4.0 [-4.0, +12.0]` W3, `+5.33 [-0.67, +12.0]` Marlin, both intervals include zero) at more saturated GPU-seconds per correct (2.65 against 2.15; 2.39 against 1.88); K=4 lost it to truncation. The two representations are two deployed quantizations of one master (`6d288887...eea5`, Arm B `checkpoint-350`); Arm B Marlin stores 3.684 numerical bits per decoder weight in 4.25 physical bits and is not uniform numerical W4. No inference policy enters a headline comparison without the same policy on its baseline.

### Section 3. CPDI sweep record, from the existing logs
- **Supervised tokens.** `3,307,137` is `num_unmasked_output_tokens_seen` at step 350, equal in all three arms: label tokens of the 2,800 rows consumed (350 x 2 x 4, 0.607 of an epoch), after header masking, with no evaluation rows. It is 8,400 under Prompt 21A's 3,315,537 for the same rows, which is 2,800 rows x 3 masked header tokens. Exposure by step: 7,289 (1), 1,203,255 (125), 1,436,467 (150), 3,307,137 (350). No "2.6M" figure for these runs is in the logs, the scripts or this file; the nearest logged values are attended tokens at step 250 (2,683,584) and 350 x the step-1 count (2,551,150). **3,307,137 is the exposure.**
- **Step 125 against step 150.** Checkpoints were saved at 125 and 350 only; held-out loss was measured at 0, 50, ..., 350, never at 125. In the sweep table the middle loss is the step-150 one; code flips, decoder digests and the behavior rows named 125 are the step-125 checkpoints.
- **No pause happened.** Each arm is one uninterrupted run (`resumed: false`, about 60 s at step 125 for the save). Training ended 03:40-03:42Z; the step-125 checkpoints were evaluated 06:01-06:24Z, after every step-350 evaluation. The pre-launch note's "evaluated in parallel" did not happen in that order; the deviation it declared (no stop at 125) did.
- **Other notes.** "Lowered held-out loss by 9% ... in any arm" holds for `orig` (8.7%) and `cpdi` (9.0%), not for `centered` (0.02%). One staging attempt at 04:28:59Z stopped before starting anything (empty Modal profile) and was not in the process notes. Hashes, losses, flip counts, the behavior table, the seven contrasts and the serving numbers match their files.

### A2. ECN reference labels, quarantine and auditor preflight
- **Labels.** `logs/20a/ecn_manual_audit_30.md` now holds 30 of 30: 8 sufficient derivation (`a2`, `a4`, `a6`, `c4`, `d1`, `d3`, `d5`, `d6`), 18 mention only, 4 wrong (`d4`, `e3`, `e4`, `e5`). `ecn_audit.py status` reports filled. Provenance, written into the file and into `artifacts/ecn_audit_23/reference_labels.json`: Johann reviewed the 30-case pack, then took ChatGPT's independent assessment; Antigravity checked raw traces and resolved `e3`; Claude Code transcribed the directive's labels without changing one. They are human-reviewed, AI-assisted, source-verified labels, not independent human judgments. Pack SHA-256 `9f5b7060...a113` before, `f2fa7b66...6e8b` with labels.
- **Quarantine (`artifacts/ecn_audit_23/quarantined_labels.json`), each re-derived from the problem statement:** `train_math/25626` (gold 428; 285 + 135 + 500/60 = 428 1/3 minutes, no rounding asked), `train_math_v4/27241` (gold 17; `15! + 18! = 15! x 4897 = 15! x 59 x 83`, so 83), `train_math_v4/24250` (gold 12; roots 2, -1, -1 give -18). None is in the Stratum A audit pool (3,114 requests with a cut, 923 problems), `shortest_natural_sft`, `random_correct_sft` or the training mixes. One hit: `opd_w3/train_math_v4/27241/g0` in the historical `opd_w3_g32_mix`, a student trace ending in `\boxed{83}`, the correct answer; no planned run uses that dataset. Quarantined problems are excluded from the pruned arm in code (`accepted_cuts`).
- **Denominators, fixed before any auditor output.** The binding gate is the frozen one over all 30 cases, unchanged. `b2`, `b4`, `b5` stay in it as negatives: the auditor is shown their wrong gold, so accepting one is a false accept. The 27-case eligible set (8 positives, 19 negatives) is reported beside it and decides nothing; it only removes negatives. `c4` is a positive; the Stratum C check is over `c1`, `c2`, `c3`, `c5`, `c6`. An abstention accepts nothing. With 8 positives the 0.90 gate needs zero false accepts and at least 5 true accepts.
- **CPU preflight (job `6b167956dccc34da945cca3d`, `cpu-upgrade`, 43 s, under one cent; `logs/23_ecn/inspect_auditor.log`):** image has vLLM 0.32.0, `GptOssForCausalLM` and `Qwen3ForCausalLM` registered, `mxfp4` with `triton_kernels` importable, `openai_harmony` and its encoding load, `reasoning_effort` is a chat request field. `openai/gpt-oss-120b` @ `b5c939de` (Apache-2.0, 65.25 GB of root safetensors, MXFP4 experts) and `Qwen/Qwen3-32B` @ `9216db57` (Apache-2.0, 65.52 GB, BF16) are both the Hub tips. Qwen3's template thinks unless `enable_thinking=False`; the fallback is served with `--reasoning-parser qwen3` and thinking on, never tuned. Not checkable without a GPU: MXFP4 kernel selection on `sm_120`.
- **Code (`ec9ee70f`).** The pilot job boxes the primary's download and load at 600 s and serves the fallback once when the primary exits, is not ready in time or answers nothing; a mathematical failure never triggers it. The fallback has its own protocol digest (`6aeb402e...a869`; the primary's `a1242293...fd44e` is unchanged), and the gate, the scaled pass (which runs only the auditor that passed, with no fallback) and the dataset manifest name the auditor that answered. Jobs stop asking 5 minutes before their limit and publish what they have. The gate report adds true and false positives and negatives, abstentions, coverage and Wilson intervals for 30 and for 27 cases.

### A3 and A4. Job modes added to `deploy_bench_22f.py`
- `int4_confirm`: `arm_b_mixed_w3w4_ple_int4`, seeds 1 and 2 of the frozen 710 prompts, then the warmed `c=1` and `c=32` serving benchmark (no earlier job mode benchmarked this target). 28-minute limit, `$1.28` at most.
- `parity`: `arm_b_mixed_w3w4_ple_int8` then `arm_b_marlin_ple_int8`, each packed in the job (both must rebuild decoder `8a09f230...bbdd` or the pack fails), 16 prompts (the first 4 of each suite of the frozen seed-0 file), one prompt per call, temperature 0, top-20 log-probabilities at every prompt position and over 32 greedy tokens. `parity-compare` counts a greedy position only up to the first token where the two continuations differ. 12-minute limit, `$0.55` at most, above the `$0.35` line; the two limits together are `$1.83` of the `$1.85` A3/A4 cap.
- **Already on disk, at no cost:** the 8-prompt batched records of earlier jobs (`deploy_22f/hybrid` and `deploy_21c3/job1`) give top-1 agreement 0.9887 over 1,504 positions, mean absolute log-probability difference 0.075, 7 of 8 greedy continuations equal. Different jobs and batched, so the new probe is still run.

### Launched
- `python -u scripts/edgethink/deploy_bench_22f.py submit --job int4_confirm --bucket johannn05/edgethink-runs --submit`: job `6b167ddc5f905d9800644003`.
- `python -u scripts/edgethink/deploy_bench_22f.py submit --job parity --bucket johannn05/edgethink-runs --submit`: job `6b167e16dccc34da945ccf13`.
- `python -u scripts/edgethink/ecn_audit.py run --bucket johannn05/edgethink-runs --submit --spent-dollars 0.0`: pilot job `6b167e3edccc34da945ccf33` (30-minute limit, `$1.38` at most); the driver scores the gate and submits the Stratum A pass (85 minutes, `$3.90` at most) only if it passes.
- Reserved while they run: `$3.21` of Hugging Face's `$52.41`. No checkpoint is staged in the bucket by any of the three; each packs on its own disk.

### Conventional W4: what was checked before its launch decision
- Recipe as written: stock `google/gemma-4-E4B-it` @ `4ecc2ba6`, symmetric W4 `g=64` with live absmax scales on 258 decoder linears (the wrapped stock model must snap to `d4e935b2...7086`, the digest #22F's `stock_w4` pack served, or the run stops before step 1), `shortest_natural_sft`, header masking, 350 steps, cosine, `lr 2.5e-6`, 18 warm-up steps, `bs 2 x ga 4`, `seed 42`, `weight_decay 0`, checkpoints at 175 and 350. After training the job refuses a checkpoint whose non-decoder tensors are not the stock ones. Never run on a GPU.
- **Storage plan (Section 5.4).** The deploy job packs on its own disk and publishes reports only, so the bucket peaks at 67.35 + 7.90 = 75.25 GB with the master staged and no packed artifact beside it. The master's second copy goes to the Modal Volume (`edgethink-runs`, one bucket-to-Volume copy, about `$0.25` of Modal's contingency line) and is hashed there; the final W4 codes and scales are packed on that Volume from that copy, checked against the job's served digest, and never staged in the bucket. Wave C exports pack in their jobs from the bucket's master the same way.

### Verification
- `python -m pytest tests/edgethink/ -v -p no:cacheprovider 2>&1 | tee logs/latest.log`: **1168 passed, 2 skipped, 2 warnings in 382.09s**. `python scripts/edgethink/gate12_probe.py check-env`: 13 passed, 1 failed (`whitehalo` is not installed on this workstation), 1 skipped (no GPU); every repository check passed. `ruff` is not installed on the workstation and was not run.
- **Open:** `competition/submission.yaml` lists `partner_tracks: ["modal"]` only, while most evaluation ran on Hugging Face Jobs; whether to add a second partner track is Johann's call. Every result field of the manifest is still empty.

## 2026-12-07 — Wave A, part 2: ECN gate failed, INT4 PLE confirmed over three seeds, parity probe, conventional W4 launched

*Commit `4bf9be3d` (code and tests) and the commit that carries this entry. Written at about 10:10Z with the conventional W4 training job running.*

### A2. ECN auditor pilot: the frozen gate failed, ECN is stopped
- **Job `6b167e3edccc34da945ccf33`** (`rtx-pro-6000`, 260 s, `$0.20`): `openai/gpt-oss-120b` @ `b5c939de` loaded in 230 s (MXFP4 runs on this GPU) and answered 30 of 30 requests in about 25 s; 50,998 prompt and 14,715 completion tokens; no fallback (`primary_failure: null`), protocol digest `a1242293...fd44e` unchanged.
- **A transport defect, found and fixed before any verdict was read.** The first gate report (`gate_report.unparsed_channels.json`) shows 30 of 30 abstentions. The server ran without a reasoning parser, so each reply's `content` is the harmony analysis channel, then `assistantfinal` (with `json` / `JSON` as content type on 16 replies), then one JSON object. All 30 replies have that exact shape (`finish_reason: stop`). `ecn_audit.final_channel_text` (`4bf9be3d`) takes the text after the last `assistantfinal` of a reply that starts with `analysis`, drops the content-type word and hands the rest to the unchanged strict parser; every other reply is untouched. The rule reads framing only. It was written with the verdict values masked; one reply's reasoning text had been printed before that (`a1`), which could not inform a rule with no free choice in it. Gate, thresholds, prompt, sampling, labels and denominators are unchanged, and no request was rerun: the stored `responses.jsonl` (sha256 `814420bd...`) was rescored.
- **Result on the stored replies (`artifacts/ecn_audit_23/pilot/gate_report.json`):**

  | | value | gate |
  |---|---|---|
  | accepted cuts | 13 | >= 5: pass |
  | true accepts / false accepts | 8 / 5 | |
  | precision | 0.615 (Wilson 95% 0.355-0.823) | >= 0.90: **fail** |
  | false accepts among `c1`, `c2`, `c3`, `c5`, `c6` | 1 (`c1`) | 0: **fail** |
  | recall | 8/8 = 1.00 (Wilson 0.676-1.00) | >= 0.50: pass |
  | abstentions | 1 (`c6`) | |
  | three-way agreement on decided cases | 14/29 = 0.48 | |

  False accepts: `a1`, `a5` (reference: mention only), `c1` (mention only, Stratum C), `e3`, `e4` (reference: wrong). The 27-case eligible set gives the same precision and recall (8 true, 5 false accepts; none of the false accepts is a quarantined-gold case). The auditor accepted every reference-sufficient cut and also 5 of 22 others, and it labelled 9 reference mention-only cases `wrong`, which the gate does not score.
- **Decision, by the frozen rule:** ECN scaling is stopped. No Stratum A audit, no ECN dataset, no ECN training. The fallback auditor is for a load failure and was not run on a mathematical failure. The reasoning recipe is locked to `shortest_natural_sft` with `HeaderMaskingCollator`. Released: `$5.30` of the ECN audit line and all of the ECN matched-training line (`$11` Modal, `$2.50` Hugging Face). Result for the write-up: an automated early-correct-answer cut is not safe at this auditor's precision; of 13 accepted cuts 5 would have pruned reasoning the reference calls insufficient or wrong.

### A3. Hybrid INT4 PLE, three seeds (job `6b167ddc5f905d9800644003`, 1,310 s, `$1.00`)
- Target `arm_b_mixed_w3w4_ple_int4` packed in the job from the Arm B master: served decoder digest `8a09f230...bbdd` (the INT8 hybrid's), 5,709,721,828 serialized bytes (5.318 GiB). Seeds 1 and 2 of the frozen 710 prompts: 710 of 710 each, 0 failed; then the warmed serving benchmark. Seed 0 is the earlier `hybrid_int4` job.
- **Three-seed means (strict), INT4 PLE against INT8 PLE on the same decoder, paired bootstrap over problems:**

  | suite | INT4 PLE | INT8 PLE | difference (95% CI) |
  |---|---|---|---|
  | dev math (150) | 53.8 (SD 1.7) | 54.4 (SD 2.0) | -0.7 [-4.2, +2.9] |
  | IFEval (160) | 81.5 | 83.5 | -2.1 [-4.6, +0.4] |
  | MMLU-Pro non-math (240) | 62.8 | 60.8 | +1.9 [-1.4, +5.3] |
  | BFCL (160) | 87.7 | 86.7 | +1.0 [-0.6, +2.9] |

  No interval excludes zero. Every point estimate is inside the 2.5-point margin; the lower bounds on dev math and IFEval are not, so this is "no loss detected", not non-inferiority at 2.5 points. Against Arm B Marlin INT8: dev math -3.6 [-7.3, 0.0], IFEval -0.6, MMLU +0.7, BFCL +1.5. Math tokens per strict-correct, pooled: 6,962 (INT4) against 6,719 (INT8 hybrid) and 6,195 (Marlin). SDs are across inference seeds of one checkpoint.
- **Serving (64 prompts, 3 trials, one RTX PRO 6000):** `c=1` 218.7 tokens/s, decode 4.57 ms/token, TTFT 17 ms; `c=32` 2,782 tokens/s (SD 51), decode 6.98 ms/token, 2.08 GPU-seconds per strict-correct (SD 0.06). INT8 hybrid from #22F: 215.5 tokens/s, 2,674 tokens/s, 2.05. INT4 PLE serves at the INT8 hybrid's speed and inside the 2.15 line.
- **Reading:** INT4 PLE stays the lead deployment form of the hybrid: 0.56 GiB smaller on disk than INT8 PLE with no detected behavior or speed cost over three seeds.

### A4. Deterministic parity, hybrid against Arm B Marlin (job `6b167e16dccc34da945ccf13`, 531 s, `$0.41`)
- Both targets packed from the Arm B master in one job; 16 prompts (the first 4 of each suite of the frozen seed-0 file), each sent alone at temperature 0 with 20 top log-probabilities per prompt position and 32 greedy tokens. No non-finite value.
- `logs/23_a3a4/parity_contrast.json`: top-1 agreement **0.9937** over 3,337 aligned positions (prompt positions 0.9930 of 2,843; aligned greedy 0.9980 of 494); mean absolute log-prob difference on the hybrid's top token **0.0098**, median 0.0005, largest 0.267; the hybrid's top token is in Marlin's top 20 at every position; 15 of 16 greedy continuations identical, the other (`dev_math-7920`) parts at token 13. Both diagnostic lines hold (>= 0.96, <= 0.10).
- **Reading:** the two serve the same codes through different kernels and agree at the level of kernel arithmetic. The 3-point dev-math gap between them in sampled evaluation is not a decoding defect of the hybrid; with these numbers it is sampling-level divergence. Caveat: 16 prompts, one GPU, batch size 1.

### Wave B. Conventional W4: smoke, then the full run
- **Smoke (job `6b1681f25f905d98006442bb`, `h200`, 216 s, `$0.30`):** `conventional_w4_23.py submit --stage train --stop-at-step 5 --submit`. First run of this training path on Hugging Face. Step-0 snap digest `d4e935b2...7086` equals the reference of `conventional_w4_g64.json`; held-out loss at step 0 `0.3981`; 258 of 258 wrapped linears with finite non-zero gradients at each of 5 steps; 2.7-6.5 s per step after the first; peak 88.8 GB reserved; header masked on 179 of 179 spans; master written (258 tensors, 7,780,467,752 bytes), hashed and staged; 1,818 other tensors equal to stock; 174 s in the job.
- **Storage.** The launcher refused the full run while the smoke's master was in the bucket (75.29 GB + 7.90 GB staged = 83.19 GB, over the 82.5 GB guard), as it should. The smoke's three outputs in `conv_w4_23/train/` (the step-5 master, `train_report.json`, `trainer_metrics.json`) were removed; the full run writes the same paths. The reports are kept in `artifacts/conv_w4_23/smoke/`. A step-5 master of a smoke is not a result.
- **Full run launched 09:59Z:** job `6b1683805f905d98006443f4`, `h200`, 55-minute limit, `$4.58` at most, code `90149a65...0590` (`4bf9be3d`): `python scripts/edgethink/conventional_w4_23.py submit --stage train --bucket johannn05/edgethink-runs --spent-dollars 0.30 --submit`. Stock `google/gemma-4-E4B-it`, symmetric W4 g=64 live absmax, `shortest_natural_sft`, 350 steps, seed 42, saves at 175 and 350.

### Spend after these jobs
- Hugging Face this session: `$1.91` (the six rows added to the ledger), leaving about `$50.50` of the authorization before the running W4 job. Modal: nothing new.

### Verification
- `python -m pytest tests/edgethink/ -v -p no:cacheprovider > logs/latest.log`: **1178 passed, 2 skipped, 2 warnings in 344.55s** on the tree committed as `4bf9be3d`.
- Scoring commands: `python scripts/edgethink/ecn_audit.py score-pilot`; `python scripts/edgethink/combined_deploy_21c3.py score-710 --completions ... --eval-dir artifacts/deploy_22f/arm_b_mixed_w3w4_ple_int4_seed{1,2} ...`; `python scripts/edgethink/score_bench_22f.py pool --arm hybrid_int4=... --arm hybrid_int8=... --arm arm_b_marlin_int8=... --contrast hybrid_int4,hybrid_int8 --contrast hybrid_int4,arm_b_marlin_int8 --out logs/23_a3a4/int4_three_seed.json`; `python scripts/edgethink/score_bench_22f.py serving --bench-dir artifacts/deploy_22f/int4_confirm_bench --tag arm_b_mixed_w3w4_ple_int4_plain ...`; `python scripts/edgethink/deploy_bench_22f.py parity-compare --reference artifacts/deploy_22f/parity/arm_b_mixed_w3w4_ple_int8.parity.json --candidate artifacts/deploy_22f/parity/arm_b_marlin_ple_int8.parity.json --out logs/23_a3a4/parity_contrast.json`.
- **Open:** the Wave C export path (`h3_affine`, `u3` from the conventional W4 master) is being written on branch `work-23c` in a separate worktree and is not merged. A worktree the agent harness had left under `.claude/worktrees/` (clean, at `main`) was removed.

## 2026-12-07 — Waves B and C, part 1: conventional W4 trained and served, H3-Affine export path and its compatibility gate

*Commits `1e835a52` and its parent (Wave C code and tests), `c424d17d` (preflight fix) and the commit that carries this entry. Written at about 10:55Z with two evaluation jobs running.*

### Wave B. Conventional W4 training (job `6b1683805f905d98006443f4`, `h200`, 1,581 s, `$2.20`)
- Recipe as launched: stock `google/gemma-4-E4B-it`, symmetric W4 g=64 live absmax on the 258 decoder linears, `shortest_natural_sft` with the masked assistant header, 350 steps, lr 2.5e-6 cosine, seed 42. One uninterrupted run, no abort.
- Step-0 snap digest `d4e935b2...7086` (the reference). Held-out loss at 0, 50, ..., 350: `0.3981, 0.3812, 0.3750, 0.3728, 0.3699, 0.3672, 0.3658, 0.3657` (-8.1%). 1,391 s of training, about 3.8 s per step at the end, peak 115.6 GB reserved. Header masked on 3,898 of 3,898 spans.
- **Master:** `decoder_master.safetensors`, 258 BF16 tensors, 7,780,467,752 bytes, sha256 `acb4226fb2416cbc4b5748367d495876765b3a37fb28c3cda50af6d7b18c9b55`. Final snap digest (the trained model on its W4 grid) `ef0cd7f83ebb8d39079aeac6f13f9ac845f2c4df0b630a5735b5a9044a5256ad`. 1,818 tensors outside the decoder linears equal stock.
- **Preserved in two places:** bucket `conv_w4_23/train/` and Modal Volume `edgethink-runs:/masters/conv_w4_23/` (`modal_stage_bucket.py --fetch`, SHA-256 on the Volume equal to the record; a `checksums.json` built from the training record was added beside the master for that tool). Bucket after it: about 75.1 GB, under the 82.5 GB guard; no packed checkpoint is staged by any Wave B or C job.

### Wave B. W4-8: conventional W4 with INT8 PLE (job `6b168a0adccc34da945cd92f`, 949 s, `$0.72`)
- Packed in the job from the staged master: served decoder digest `ef0cd7f8...56ad`, equal to the trained snap; all 258 linears in 4-bit Marlin words; 4.25 bpw; 7,504,377,444 serialized bytes (6.989 GiB). 710 of 710, 0 failed.
- **Seed 0, strict, with paired 95% intervals against the stored seed-0 runs (single inference seed, uncorrected):**

  | suite | conv. W4-8 | stock W4-8 (untrained) | stock BF16 | hybrid INT8 (Arm B) | Arm B Marlin INT8 |
  |---|---|---|---|---|---|
  | dev math (150) | **56.0** | 42.7 | 46.7 | 56.7 | 59.3 |
  | IFEval (160) | 81.3 | 78.1 | 80.0 | 85.0 | 80.0 |
  | MMLU-Pro non-math (240) | **67.5** | 64.6 | 67.5 | 60.4 | 64.6 |
  | BFCL (160) | 88.8 | 87.5 | 83.8 | 88.1 | 86.3 |
  | math tokens per strict-correct | 6,412 | 8,345 | 7,379 | 6,287 | 5,946 |

  Against untrained stock W4: math `+13.3 [+4.7, +22.0]`, others inside their intervals. Against the hybrid INT8: math `-0.7 [-8.0, +6.7]`, IFEval `-3.8 [-10.0, +2.5]`, MMLU-Pro `+7.1 [+1.2, +12.9]`, BFCL `+0.6`. Against Arm B Marlin: math `-3.3 [-10.0, +3.3]`, MMLU-Pro `+2.9 [-2.9, +8.8]`. Against uniform affine W3 (Arm B): math `+2.0`, MMLU-Pro `+7.9 [+1.2, +14.2]`. Math truncation 9.3%, boxed-valid 88.7% (the hybrid: 4.0%, 95.3%).
- **Serving:** `c=1` 208.2 tokens/s; `c=32` 2,522 tokens/s (SD 59), 2.24 GPU-seconds per strict-correct (SD 0.13).
- **Reading:** one training run from stock at W4 reaches the Arm B hybrid's math and keeps stock's MMLU-Pro, which the Arm B lineage lost (60.4 against 67.5). It is 1.67 GiB larger than the hybrid with INT4 PLE and a little slower. Lineage and grid differ together from the W3 arms (the `not_matched` list of the driver), so this is a Pareto point, not a bit-width effect. It qualifies as the stronger master for Wave C. One inference seed: the MMLU-Pro interval is not corrected for the four suites.

### Wave C. Export path from the conventional W4 master (`a3a3fd9d`/`1e835a52` on `work`, written on `work-23c`)
- **Decoders added to `deploy_bench_22f.py` (existing targets unchanged; their configs and accounting are pinned by digest in the new tests):**

  | target | gate/up (84 layers) | q/k/v/o and down (174 layers) | PLE |
  |---|---|---|---|
  | `conv_w4_h3_affine_ple_int8` / `_int4` (H3-Affine-8 / -4) | INT3 asymmetric affine g=32, `affine8_int3_iter` on the continuous master with moments of this master, dense 3-bit words and zero points, Humming | symmetric INT4 g=64, the trained grid, Marlin | INT8 / INT4 |
  | `conv_w4_u3_ple_int8` (U3-8) | affine INT3 g=32, Humming | the same, all 258 | INT8 |
  | `conv_w4_marlin_ple_int4` (W4-4) | symmetric INT4 g=64, Marlin | the same, all 258 | INT4 |

- `affine8_int3_iter` is the Arm B anchor's call (`rep.snap_uniform`), unchanged. Calibration is the anchor's: `artifacts/act_calibration/rows/calibration_rows.jsonl` (sha256 `0cf864e3...28c5`), 172 training-mix rows, 219,878 tokens; no evaluation prompt and nothing sealed. No Arm B digest is expected anywhere: the binding is the trained snap digest of the training record.
- **`verify-reference` (hard gate after every pack):** rebuilds each linear from the source and requires the packed tensors to hold exactly its codes, scales, zero points and dequantized BF16 weight, 258 of 258; with the trained snap digest it also requires the source's W4 snap to be that digest and every W4 layer's packed codes and scales to be the trained ones.
- `h3_affine_23.py` is the job driver (`submit --stage {smoke,eval}`, `$4.00` cap, moments collected once and named by SHA-256 afterwards, affine parameters published once per decoder, no packed checkpoint staged). `conventional_w4_23.overlay_source` is the master check and overlay, shared with the W4 deploy job.
- **Static preflight (`h3_affine_vllm_preflight.py`, `cpu-upgrade`, 24 s):** compressed-tensors 0.17.0 parses the three groups with their grids intact; vLLM's `CompressedTensorsConfig` resolves `gate_up_proj` to the one 3-bit asymmetric g=32 group through both members, `down_proj`, `qkv_proj` and `o_proj` to the 4-bit symmetric g=64 group, the PLE to `CompressedTensorsEmbeddingWNA16Int`; each of the 258 linears is in exactly one group and none is ignored. The first attempt (`6b168a5d...`) died reading its payload (`Path.is_file` on a 10 kB base64 string); fixed in `c424d17d`.
- **GPU smoke (job `6b168be8dccc34da945cdb6f`, 402 s, `$0.31`), `conv_w4_h3_affine_ple_int8`:**
  - master verified against the training record; moments collected on the overlaid model in 34 s (172 rows, 219,878 positions, 258 layers), sha256 `f6b542bf...ce2a`, 3.9 MB, published to `conv_w4_23/wave_c/calibration/`;
  - reference gate: codes, scales, zero points and dequantized weights exact on 258 of 258; source W4 snap `ef0cd7f8...56ad` equals the trained snap; **174 of 174 W4 layers hold the trained codes and scales** (attention and down carry no additional quantization error over conventional W4; gate and up do, by construction);
  - live dispatch: `HummingLinearKernel` on `gate_up_proj`, `MarlinLinearKernel` on `down_proj`, `qkv_proj`, `o_proj`; PLE and unquantized modules as expected; finite outputs;
  - 7,323,755,252 serialized bytes, 3.879 numerical bpw, 7.28 GiB resident weights; reference decoder digest `1aa88e95...8adb`; `model.safetensors` sha256 `4ef3e617...2f7a`; affine parameters sha256 `3049efa3...84bc` (206 MB, 84 layers).
  - **Storage note:** this file is only 0.17 GiB smaller than W4-8 (6.821 against 6.989 GiB): affine g=32 gate/up carry a 16-bit scale and a zero point per 32 weights. The behavior runs decide whether that is worth anything.
- **Running:** `6b168ddb4c44166858b4b147` (H3-Affine-8 and -4: seed 0 and serving, 64-minute limit, `$2.93` at most) and `6b168eff6189de81a1f4092d` (W4-4, 35 minutes, `$1.60` at most, charged to the conventional W4 line).

### Spend
- Hugging Face this session: `$5.14` by run times (`$1.91` before, W4 training `$2.20`, W4-8 `$0.72`, smoke `$0.31`), leaving about `$47.27` before the two running jobs. By line: conventional W4 `$3.22` of `$7.00`; Wave C `$0.31` of `$4.00`. Modal: one Volume copy, about `$0.25`, from contingency.

### Verification
- `python -m pytest tests/edgethink/ -v -p no:cacheprovider > logs/latest.log`: **1239 passed, 2 skipped, 2 warnings in 346.92s** on `1e835a52`; `tests/edgethink/test_h3_affine_23.py` 49 passed again on `c424d17d`.
- Not verified off the GPU before the smoke and now measured by it: the real packer on 258 layers, the determinism of the affine snap between pack and reference, kernel dispatch.

## 2026-12-07 — Waves B and C, part 2: W4-4, H3-Affine-8/-4 and U3-8 measured; Case B recovery selected

*Commit `76dc0dba` ran every job below; this entry is the commit that carries it. Written at about 12:00Z. No job running.*

### Correction to "Wave A, part 2"
- The A3 reading said INT4 PLE makes the Arm B hybrid "0.56 GiB smaller on disk than INT8 PLE". That figure was not measured and is wrong. From the two pack records: 7,119,007,972 bytes (6.630 GiB, `logs/23_a3a4/hybrid_int8_pack.json`) with INT8 PLE and 5,709,721,828 bytes (5.318 GiB) with INT4 PLE, a difference of **1.31 GiB**. The behavior and serving numbers of that entry are unaffected.

### Seed 0 of the frozen 710 prompts, every deployment of the conventional W4 master
All four were packed in their jobs from the staged master (`acb4226f...9b55`), passed `verify-reference` at 258 of 258 on codes, scales, zero points and dequantized weights, and dispatched as intended. Commands: `python scripts/edgethink/h3_affine_23.py submit --stage eval --target <t> [--moments-sha256 f6b542bf...ce2a] --bucket johannn05/edgethink-runs --spent-dollars <spent> --submit`.

| | W4-8 | W4-4 | H3-Affine-8 | H3-Affine-4 | U3-8 | Arm B hybrid INT8 / INT4 (seed 0) |
|---|---|---|---|---|---|---|
| dev math strict (150) | 56.0 | 54.7 | 53.3 | 50.0 | 43.3 | 56.7 / 54.0 |
| dev math relaxed | 56.7 | 54.7 | 53.3 | 50.7 | 44.0 | 57.3 / 54.7 |
| IFEval (160) | 81.3 | 83.8 | 81.3 | 78.8 | 80.6 | 85.0 / 81.3 |
| MMLU-Pro non-math (240) | 67.5 | 64.2 | 57.1 | 58.8 | 56.7 | 60.4 / 64.6 |
| BFCL (160) | 88.8 | 90.0 | 87.5 | 88.1 | 90.6 | 88.1 / 86.3 |
| boxed-valid / truncated (math) | 88.7 / 9.3 | 86.0 / 14.7 | 90.0 / 8.7 | 86.7 / 12.7 | 88.0 / 11.3 | 95.3 / 4.0, 91.3 / 8.0 |
| math tokens per strict-correct | 6,412 | 6,911 | 6,838 | 7,717 | 8,741 | 6,287 / 7,043 |
| serialized GiB | 6.989 | 5.676 | 6.821 | 5.508 | 6.692 | 6.630 / 5.318 |
| resident weights GiB | (not probed) | 6.18 | 7.28 | 5.97 | 7.17 | 5.88 (INT4) |
| decoder bits per weight | 4.25 | 4.25 | 3.879 | 3.879 | 3.594 | 3.684 |
| `c=32` tokens/s | 2,522 | 2,620 | 2,767 | 2,824 | 2,845 | 2,674 / 2,782 |
| `c=32` GPU-s per strict-correct | 2.24 | 2.13 | 2.21 | 2.20 | 2.82 | 2.05 / 2.08 |

Paired differences (95% interval over problems, one inference seed, uncorrected):
- **H3-Affine-8 minus W4-8:** math `-2.7 [-9.3, +4.0]`, IFEval `0.0`, MMLU-Pro `-10.4 [-16.2, -4.6]`, BFCL `-1.2`.
- **H3-Affine-4 minus W4-4:** math `-4.7 [-12.0, +2.7]`, IFEval `-5.0 [-11.2, +0.6]`, MMLU-Pro `-5.4 [-11.2, +0.4]`, BFCL `-1.9`.
- **H3-Affine-4 minus Arm B hybrid INT4:** math `-4.0 [-10.0, +2.0]`, MMLU-Pro `-5.8 [-11.7, 0.0]`, BFCL `+1.9`.
- **W4-4 minus W4-8:** math `-1.3`, IFEval `+2.5`, MMLU-Pro `-3.3 [-8.8, +2.1]`, BFCL `+1.2`; none excludes zero. **W4-4 minus Arm B hybrid INT4:** math `+0.7`, IFEval `+2.5`, MMLU-Pro `-0.4`, BFCL `+3.8 [+0.6, +7.5]`.
- **U3-8 minus W4-8:** math `-12.7 [-20.7, -5.3]`, MMLU-Pro `-10.8 [-16.7, -5.0]`. **U3-8 minus the trained uniform affine W3 of Arm B:** math `-10.7 [-18.7, -2.7]`.

### Reading
- **Storage.** Post-hoc H3-Affine saves 0.17 GiB against W4 at either PLE width and is larger than the Arm B hybrid (symmetric g=64 gate/up) at the same PLE: affine g=32 costs a scale and a zero point per 32 weights. The PLE width is the larger storage lever here: 1.31 GiB.
- **Learning.** The W4 master's advantage does not survive a post-hoc move of gate/up to 3 bits: MMLU-Pro falls 10 points with INT8 PLE, about 5 with INT4 PLE, math 3 to 5. Attention and down are bit-identical to W4 in these files, so the loss is the gate/up quantization alone. Uniform post-hoc W3 loses math as well (43.3), 11 points under the Arm B uniform W3 that was trained on its grid: three-bit weights need training on the grid; calibration does not replace it.
- **Inference.** Humming on gate/up is faster than all-Marlin (2,767-2,824 against 2,522-2,620 tokens/s at `c=32`), but H3-Affine's GPU-seconds per strict-correct is not better than W4-4's because it is less often right.
- **Screening heuristics of the directive (math about 56, MMLU-Pro about 64, boxed about 90, resident 7.3 / 6.0 GiB):** W4-8 meets the behavior ones; W4-4 is 1.3 under on math and at 64.2 on MMLU-Pro; H3-Affine-8 and -4 meet the resident sizes (7.28, 5.97) and miss math and MMLU-Pro; U3-8 misses both by more.
- **Standing after seed 0.** Conventional W4-4 is level with the Arm B hybrid INT4 on behavior (no interval excludes zero except BFCL in W4's favor) at 0.36 GiB more. The predominantly three-bit lead is still the Arm B hybrid with INT4 PLE. Neither claim is confirmed beyond one inference seed for the W4 files.

### Decision: directive Section 8, Case B
- W4 keeps knowledge and reasoning; H3-Affine loses more than two points on math and knowledge. The one recovery run under the `$5.00` line is the directive's primary: native H3-Affine hybrid QAT-SFT from the preserved W4 master, gate/up on the fixed affine W3 g=32 grid already published (`affine_params_conv_w4_h3_affine.safetensors`, `3049efa3...84bc`), attention and down on live symmetric W4 g=64, `shortest_natural_sft`, header masking, weight decay 0. The schedule, the intermediate pause and the futility gate are fixed in code before launch; that code is being written on branch `work-23d` and is not merged.
- What even a full recovery buys is known in advance from the table: W4-4's behavior at about 5.51 GiB against 5.68 GiB, with Humming's speed. A symmetric g=64 gate/up variant from this master would be about as small as the Arm B hybrid, but it is a different grid from the directive's and was not chosen here.

### Spend
- Hugging Face this session: `$8.87` by run times, leaving about `$43.54`. By line: conventional W4 `$4.16` of `$7.00` (smoke, training, W4-8, W4-4); Wave C `$3.10` of `$4.00`. Modal unchanged (one Volume copy).

### Verification
- Scoring: `combined_deploy_21c3.py score-710`, `score_bench_22f.py serving` and `score_bench_22f.py pool` per target; outputs in `logs/23_w4/` and `logs/23c/` (`h3_seed0_contrasts.json`, `u3_seed0_contrasts.json`, `conv_w4_int4_seed0_contrasts.json`). No code changed since `76dc0dba`, whose suite result is in the entry above.

## 2026-12-07 — Wave D: native H3-Affine hybrid QAT-SFT from the W4 master, trained, gated at a real pause, deployed and measured

*Commits `a5d39208` to `4366a519` (hybrid quantizer, screen and gate, deploy targets, job driver), `025661e3` and `edfaf323` (fixes from the two smokes), `aa5b7fc0` (B200 smoke driver, not run) and the commit that carries this entry. Written at about 17:50Z. No job running.*

### What was run
- **Recipe, fixed in code before the full run:** start from the conventional W4 master (`acb4226f...9b55`); gate/up (84 layers) fake-quantized on the fixed affine INT3 g=32 scales and zero points Wave C published (`3049efa3...84bc`), attention and down (174 layers) on live symmetric W4 g=64; `shortest_natural_sft`, completion-only loss, masked assistant header, lr 2.5e-6, 18 warmup steps, one 250-step cosine, weight decay 0, seed 42; Halo's own SFT script, paused on the full checkpoint of step 125 and resumed from it. New module `quantization/hybrid_affine.py` only moves layers between the two existing wrappers; `ste.py`, `fixed_clip.py`, `affine_ste.py` and `halo/` are untouched.
- **Screen (development only):** 48 DeepScaleR problems no split uses and 96 non-math MMLU-Pro test questions outside the frozen 240, disjoint by source row and by text from the 2,280 frozen requests and the 4,749 training and held-out rows; the math pool was already deduplicated against the sealed benchmarks when it was built. It is the same benchmark as the frozen MMLU-Pro suite, other rows, so it says where a checkpoint is heading and is not a held-out estimate. Greedy, thinking on, caps 3,072 / 1,536 tokens.
- **Gate at the pause, as launched:** stop on math accuracy down 8 points or more, question accuracy down 5 or more, boxed-valid down 10 or more, truncation up 10 or more, held-out loss above step 0, or none of math, questions and loss improved.

### Two smokes and what they changed (both before the full run)
- **Smoke 1 (job `6b16a73e544e98e3afe7c571`, `h200`, 654 s, `$0.91`): failed at the resume.** Passed before that: the wrapped model at step 0 fake-quantizes to `1aa88e95...8adb`, the decoder Wave C served as H3-Affine; gradients finite and non-zero on 258 of 258 layers; 84 affine buffers unchanged; full checkpoint written. On the resume Halo loads the checkpoint's weights and the loader asked them for the stock snap. Fixed in `025661e3`: the resume takes the exploratory loader's checkpoint route, keeps the masters and requires them to fake-quantize to the digest the stage record holds.
- **The screen as first written was unusable.** With thinking off the step-0 model boxed 1 of 8 math answers and half were cut at 1,536 tokens. Changed in `025661e3` before any full-run number existed: thinking on, and the boxed-valid and truncation clauses became differences from step 0 in place of fixed levels (0.75 / 0.30), with a refusal to gate on a step-0 accuracy under 15% (math) or 30% (questions). This is a change to the prespecified gate made on a 24-item, 5-step smoke; the math and question clauses did not change.
- **Smoke 2 (job `6b16ad206189de81a1f44843`, 715 s, `$0.99`): passed in the job, lost its last files.** Resume began on step 5 with the checkpoint's digest and the same held-out loss before and after (0.39390); two more steps; master extracted. Nothing written in the job's last minutes reached the bucket, the 7.8 GB master included. Two CPU jobs could not reproduce the loss (7.4 GB written through the mount landed with and without `fsync`); the cause is not established. Fixed in `edfaf323` by not trusting the mount: the job lists its folder through the Hub, waits, uploads a missing file directly with `hf buckets cp` and fails if a file is not listed at its size. Checked for real on the trainer image in a CPU job (one file delivered by the mount, one uploaded directly).
- **Bucket space:** the smokes could not stage with 76.1 GB used against the 82.5 GB guard. The bucket's copy of `checkpoints/pilot_a_w3_g32_act_step974/model.safetensors` (15.9 GB) was removed; the checkpoint remains on the Modal Volume (`edgethink-runs:/checkpoints/pilot_a_w3_g32_act_step974/`, 14.8 GiB) and no pending job reads the bucket copy. Its small files are still in the bucket. Bucket now about 68 GB.

### Full run (job `6b16de0cee3e16bc21af9a34`, `h200`, 1,952 s, `$2.71`)
- Step 0 digest `1aa88e95...8adb` (the served H3-Affine decoder). Gradients on 258 of 258 layers at steps 1-4 and 126-129. Header masked on 1,550 of 1,550 spans in stage 1. Peak 115.8 GB reserved.
- **Held-out loss:** `0.3956, 0.3994, 0.3947, 0.3934, 0.3902, 0.3869, 0.3859` at steps 0, 50, 100, 125, 150, 200, 250 (-2.5%).
- **Pause at step 125 (a real stop: process ended, checkpoint with optimizer, scheduler and RNG on disk):**

  | | step 0 | step 125 | gate |
  |---|---|---|---|
  | math, 48 | 19 (39.6%) | 22 (45.8%) | improved |
  | questions, 96 | 53 (55.2%) | 49 (51.0%) | down 4.2, limit 5.0 |
  | boxed-valid | 64.6% | 62.5% | down 2.1, limit 10 |
  | truncated | 29.9% | 32.6% | up 2.8, limit 10 |
  | held-out loss | 0.3956 | 0.3934 | below step 0 |

  Decision `continue`, no stop reason. The evidence at the pause was mixed and the question clause was one item from stopping; the screen did not predict the frozen-suite result below, where MMLU-Pro rose.
- **Resume:** began on step 125 with fake-quantized digest `c30d2ada...bf6e`, equal to the stage record; held-out loss at 125 identical before and after (0.3933853507).
- **Master:** `h3_qat_23/train/decoder_master.safetensors`, 258 BF16 tensors, 7,780,467,752 bytes, sha256 `c109dac12f1c4f587287b9bad03594c80b38696b317ac5ca134e9e79e139bc34`; final fake-quantized digest `441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe`. 84 affine scale and zero-point buffers byte-identical to the published file; 1,818 tensors outside the decoder linears equal stock; 4,585,774 of 26,378,240 live W4 scale groups changed (17.4%), in all 174 layers. The Hub listed every published file at its size after 45 s; none needed a direct upload.
- **Preserved in two places:** the bucket folder and Modal Volume `edgethink-runs:/masters/h3_qat_23/` (`modal_stage_bucket.py --source h3_qat_23/train --fetch decoder_master.safetensors --sha256 ...=c109dac1... --dest masters/h3_qat_23`; SHA-256 on the Volume equal to the record, 32 s; a `checksums.json` was added beside the master for that tool). The W4 master is unchanged.

### Deployment (jobs `6b16e63cee3e16bc21afb51f`, 1,165 s, `$0.89`; `6b16eb9ed4e4160c761b2f32`, 748 s, `$0.57`)
- Packed in each job from the staged master on the published affine parameters (no moments, no new search). `verify-packed`: 258 of 258 decoder layers exact, served decoder digest `441ddfb2...7dfe` equal to the training job's final fake-quantized digest, 84 gate/up layers on the published scales and zero points. So the native deployment computes with the weights the fake-quantized model trained with. Dispatch: Humming on `gate_up_proj`, Marlin on `down_proj`, `qkv_proj`, `o_proj`. 710 of 710 in both, 0 failed.

  | seed 0, strict | H3-QAT-8 | H3-QAT-4 | H3-Affine-8 / -4 (post hoc) | W4-8 / W4-4 | Arm B hybrid INT8 / INT4 |
  |---|---|---|---|---|---|
  | dev math (150) | **61.3** | **56.7** | 53.3 / 50.0 | 56.0 / 54.7 | 56.7 / 54.0 |
  | IFEval (160) | 83.8 | 81.9 | 81.3 / 78.8 | 81.3 / 83.8 | 85.0 / 81.3 |
  | MMLU-Pro non-math (240) | 64.6 | 62.5 | 57.1 / 58.8 | 67.5 / 64.2 | 60.4 / 64.6 |
  | BFCL (160) | 86.9 | 88.8 | 87.5 / 88.1 | 88.8 / 90.0 | 88.1 / 86.3 |
  | boxed-valid / truncated (math) | 92.0 / 8.0 | 90.7 / 8.0 | 90.0 / 8.7, 86.7 / 12.7 | 88.7 / 9.3, 86.0 / 14.7 | 95.3 / 4.0, 91.3 / 8.0 |
  | math tokens per strict-correct | 6,095 | 6,436 | 6,838 / 7,717 | 6,412 / 6,911 | 6,287 / 7,043 |
  | serialized GiB | 6.821 | 5.508 | 6.821 / 5.508 | 6.989 / 5.676 | 6.630 / 5.318 |
  | resident weights GiB | 7.28 | 5.97 | 7.28 / 5.97 | n.p. / 6.18 | n.p. / 5.88 |
  | decoder bits per weight | 3.879 | 3.879 | 3.879 | 4.25 | 3.684 |
  | `c=32` tokens/s | not run | 2,798 (SD 178) | 2,767 / 2,824 | 2,522 / 2,620 | 2,674 / 2,782 |
  | `c=32` GPU-s per strict-correct | not run | 1.99 (SD 0.25) | 2.21 / 2.20 | 2.24 / 2.13 | 2.05 / 2.08 |

- **Paired differences (95% interval over problems, one inference seed, one training run, uncorrected):**
  - **H3-QAT-8 minus H3-Affine-8:** math `+8.0 [+0.7, +15.3]`, IFEval `+2.5 [-2.5, +7.5]`, MMLU-Pro `+7.5 [+2.1, +12.9]`, BFCL `-0.6`.
  - **H3-QAT-4 minus H3-Affine-4:** math `+6.7 [0.0, +13.3]`, IFEval `+3.1 [-2.5, +8.8]`, MMLU-Pro `+3.8 [-1.7, +9.6]`, BFCL `+0.6`.
  - **H3-QAT-8 minus W4-8:** math `+5.3 [0.0, +11.3]`, IFEval `+2.5`, MMLU-Pro `-2.9 [-8.3, +2.5]`, BFCL `-1.9 [-5.0, +0.6]`.
  - **H3-QAT-4 minus W4-4:** math `+2.0 [-5.3, +8.7]`, IFEval `-1.9`, MMLU-Pro `-1.7 [-7.5, +4.2]`, BFCL `-1.2`.
  - **H3-QAT-8 minus Arm B hybrid INT8:** math `+4.7 [-2.0, +11.3]`, IFEval `-1.2`, MMLU-Pro `+4.2 [-1.2, +9.6]`, BFCL `-1.2`.
  - **H3-QAT-4 minus Arm B hybrid INT4:** math `+2.7 [-4.0, +9.3]`, IFEval `+0.6`, MMLU-Pro `-2.1 [-7.9, +3.8]`, BFCL `+2.5 [+0.6, +5.0]`.
  - **H3-QAT-4 minus H3-QAT-8:** math `-4.7 [-10.7, +0.7]`, MMLU-Pro `-2.1`, BFCL `+1.9`; none excludes zero.

### Reading
- **Learning.** Training on the grid recovers what the post-hoc move of gate/up to three bits lost: with INT8 PLE math and MMLU-Pro both rise with intervals above zero; with INT4 PLE both point estimates rise and the math interval touches zero. The directive's promising bar (about +2 math or +3 MMLU-Pro without material loss elsewhere) is met at both widths. 250 steps at this learning rate moved held-out loss by 2.5%, so the gain is from adapting to the grid, not from much more fitting.
- **Against the same-master W4.** No difference is detected at either PLE width except math in H3-QAT's favor at INT8 (interval touching zero). MMLU-Pro point estimates stay 1.7 to 2.9 under W4. H3-QAT is 0.17 GiB smaller and, at `c=32`, somewhat faster with fewer GPU-seconds per strict-correct (1.99 against 2.13; SD 0.25, one job each).
- **Against the Arm B hybrid.** At INT4 PLE the two are level on behavior (only BFCL separates, in H3-QAT's favor); the Arm B hybrid is 0.19 GiB smaller (symmetric g=64 gate/up carry no zero points and half the scales). At INT8 PLE H3-QAT is ahead on math and MMLU-Pro by point estimate, neither interval excluding zero.
- **Screening heuristics of the directive (math about 56, MMLU-Pro about 64, boxed about 90, resident 7.3 / 6.0 GiB):** H3-QAT-8 meets all four (61.3, 64.6, 92.0, 7.28). H3-QAT-4 meets math, boxed and resident (56.7, 90.7, 5.97) and is 1.5 under on MMLU-Pro.
- **Limits.** One training run, one inference seed per file, intervals uncorrected across four suites and many contrasts; the INT4-against-INT8 gap inside H3-QAT (math 4.7) is the size of seed noise seen elsewhere. Lineage, grid and horizon differ together from the Arm B hybrid (W4 master of 350 steps plus 250 on the hybrid grid, against Arm B's own lineage), so this is a Pareto point and says nothing about affine against symmetric gate/up grids. Nothing here is a non-inferiority claim.
- **Standing.** Three predominantly three-bit-in-gate/up candidates near 5.3 to 5.5 GiB are now level on seed 0: Arm B hybrid INT4 (three seeds already), H3-QAT-4 and, as the four-bit control, W4-4. H3-QAT-8 has the best math of any quantized file measured in this project at 6.82 GiB. Which one is confirmed is Wave E's question (more inference seeds on the frozen prompts), not settled here.

### Decisions
- **Section 9 (precision redistribution): skipped.** Its condition is that H3-Affine stays meaningfully weaker than the same-master W4; after the recovery no such gap is detected, and no sensitivity diagnostic exists that would justify another allocation.
- **Section 10 (CPDI): not run.** No new corrective objective has shown the required gain from an Original master.
- **Section 11 (B200 smoke): not run yet.** The driver (`scripts/edgethink/modal_b200_smoke_23.py`, `aa5b7fc0`, 39 tests) targets the Arm B hybrid INT4 and its Marlin fallback from the Volume's Arm B export. At Modal's listed B200 price (`$7.49/h`, read on modal.com/pricing on 2026-12-07, to be confirmed at launch) the `$1.50` cap holds the lead target in full and not the fallback. It is held until the candidate for confirmation is chosen, so that it smokes the file that will be submitted.

### Spend
- **Hugging Face this session: `$14.96` by run times, leaving about `$37.45`.** Wave D line: `$4.17` of `$5.00` (training `$2.71`, H3-QAT-4 `$0.89`, H3-QAT-8 `$0.57`). The two smokes (`$1.90`) and four CPU test jobs (under `$0.01`) are charged to the released ECN matched-training Hugging Face funds (`$2.50`), a reallocation inside the authorization: the smokes validated infrastructure and would otherwise have pushed the line's worst case over its cap. Conventional W4 `$4.16` of `$7.00`, Wave C `$3.10` of `$4.00`, unchanged.
- **Modal:** one more Volume copy (32 s of a 4-CPU container, about `$0.15` by the earlier copy's rate; Modal's bill is authoritative), from contingency.

### Verification
- `python -m pytest tests/edgethink/ -v -p no:cacheprovider > logs/latest.log`: **1359 passed, 2 skipped, 2 warnings in 366.22s** on `edfaf323`. No code has changed since.
- Scoring: `combined_deploy_21c3.py score-710 --completions artifacts/h3_qat_23/deploy/eval__<target>/<target>_seed0.completions.jsonl --eval-dir artifacts/deploy_22f/<target>_seed0 --label <target> --out logs/23d/scores/<target>_seed0.json`; `score_bench_22f.py serving --bench-dir artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int4 --tag h3_qat_ple_int4_plain`; `score_bench_22f.py pool` with the arms above into `logs/23d/h3qat_int4_seed0_contrasts.json` and `logs/23d/h3qat_int8_seed0_contrasts.json`. Reports: `artifacts/h3_qat_23/{smoke_1_failed_resume,smoke,train,deploy}/` (local).

### Open
- The loss of the second smoke's last files through the bucket mount is unexplained. Every job that stages something unique should confirm it through the Hub as `h3_qat_23.py` now does; the earlier drivers do not.
- Ruff is not installed on this workstation and no in-image lint was run on the new files.
- The pause screen's question clause nearly stopped a run that then gained on the frozen suite: 96 items is a noisy gate at a 5-point limit.

## 2026-12-07 — Wave E, part 1: three inference seeds per candidate on the frozen prompts; H3-QAT-4 selected for confirmation

Commit at the launches: `2aec490b` (`feat(23e)`: `--eval-seed` on `h3_affine_23.py submit` and `run-job`, frozen seeds `(0, 1, 2)`, Wave E cap `$4.50`). Files changed in this entry: `docs/RUN_LOG.md` only.

### Jobs
- `python scripts/edgethink/h3_qat_23.py submit --stage deploy --target h3_qat_ple_int4 --target h3_qat_ple_int8 --eval-seed 1 --eval-seed 2 --no-bench --run-tag confirm_h3_qat --launch` → job `6b16f36bd4e4160c761b66b3`, RTX PRO 6000, 2,022 s, `$1.54`. Report `passed: true`: both files re-packed from the bucket master (sha256 `c109dac1...bc34`), packed decoder digest `441ddfb2...7dfe` equal to the trained digest at both widths, `gate_up_proj` on `HummingLinearKernel` and the rest on `MarlinLinearKernel`, resident 5.97 and 7.28 GiB, four evaluation passes of 710 prompts.
- `python scripts/edgethink/h3_affine_23.py submit --stage eval --target conv_w4_marlin_ple_int4 --eval-seed 1 --eval-seed 2 --no-bench --run-tag confirm_w4_int4 --launch` → job `6b16f3b2d4e4160c761b67a6`, RTX PRO 6000, 1,064 s, `$0.81`. Report `passed: true`.
- Local outputs: `artifacts/h3_qat_23/deploy/eval_confirm_h3_qat/`, `artifacts/conv_w4_23/wave_c/eval_confirm_w4_int4/`; scores `logs/23e/scores/`; pooled contrasts `logs/23e/three_seed_contrasts.json`.

### Three-seed means (seeds 0, 1, 2; 150 math, 160 IFEval, 240 MMLU-Pro, 160 BFCL per seed)

| File | Size (GiB) | Strict math | IFEval | MMLU-Pro | BFCL | Boxed valid | Truncated | Tokens per strict-correct |
|---|---|---|---|---|---|---|---|---|
| H3-QAT-4 (trained hybrid, INT4 PLE) | 5.508 | 56.4 | 83.1 | 64.6 | 88.8 | 90.7 | 8.9 | 6,513 |
| H3-QAT-8 (trained hybrid, INT8 PLE) | 6.821 | 56.0 | 82.5 | 64.7 | 88.5 | 90.9 | 8.4 | 6,624 |
| W4-4 (conventional W4, INT4 PLE) | 5.68 | 55.3 | 83.8 | 64.3 | 89.0 | 88.7 | 10.9 | 6,730 |
| Arm B hybrid, INT4 PLE | 5.32 | 53.8 | 81.5 | 62.8 | 87.7 | 90.0 | 8.4 | 6,969 |
| Arm B hybrid, INT8 PLE | 6.63 | 54.4 | 83.5 | 60.8 | 86.7 | 91.3 | 6.4 | 6,728 |
| Stock BF16 | 15.36 resident | 51.1 | 81.5 | 69.3 | 80.8 | 77.1 | 6.2 | 6,767 |
| Stock W4 (Marlin, INT8 PLE) | n/a | 39.6 | 80.8 | 65.1 | 87.5 | 69.3 | 6.2 | 9,140 |

Per-seed strict math: H3-QAT-4 `56.7, 56.7, 56.0`; H3-QAT-8 `61.3, 54.7, 52.0`; W4-4 `54.7, 56.7, 54.7`; Arm B hybrid INT4 `54.0, 55.3, 52.0`. Sizes of W4-4 and the Arm B files are the earlier entries' figures (H3-QAT-4 is 0.17 GiB under W4-4 and 0.19 GiB over the Arm B hybrid INT4).

### Paired contrasts, pooled over three seeds (points, 95% interval, 10,000 prompt-level resamples, uncorrected)
- **H3-QAT-4 minus Arm B hybrid INT4:** math `+2.7 [-1.8, +7.1]`, IFEval `+1.7 [-2.1, +5.6]`, MMLU-Pro `+1.8 [-1.7, +5.3]`, BFCL `+1.0 [-0.2, +2.5]`.
- **H3-QAT-4 minus W4-4:** math `+1.1 [-3.3, +5.6]`, IFEval `-0.6 [-3.5, +2.3]`, MMLU-Pro `+0.3 [-2.9, +3.5]`, BFCL `-0.2 [-1.9, +1.5]`.
- **H3-QAT-8 minus H3-QAT-4:** math `-0.4 [-3.8, +2.9]`, IFEval `-0.6`, MMLU-Pro `+0.1 [-2.9, +3.2]`, BFCL `-0.2`.
- **H3-QAT-8 minus Arm B hybrid INT8:** math `+1.6 [-2.2, +5.3]`, IFEval `-1.0`, MMLU-Pro `+3.9 [+0.3, +7.5]`, BFCL `+1.9 [+0.2, +3.8]`.
- **W4-4 minus Arm B hybrid INT4:** math `+1.6 [-2.9, +6.0]`, IFEval `+2.3`, MMLU-Pro `+1.5 [-2.4, +5.4]`, BFCL `+1.2 [-0.2, +2.9]`.
- **H3-QAT-4 minus stock BF16:** math `+5.3 [+0.2, +10.4]`, IFEval `+1.7 [-2.1, +5.4]`, MMLU-Pro `-4.7 [-8.1, -1.4]`, BFCL `+7.9 [+4.6, +11.3]`.
- **H3-QAT-8 minus stock W4:** math `+16.4 [+11.1, +22.0]`, IFEval `+1.7`, MMLU-Pro `-0.4 [-3.9, +3.1]`, BFCL `+1.0`.

### Reading
- **The seed-0 lead of H3-QAT-8 did not hold.** Its 61.3 on math was the top of a 52.0 to 61.3 spread; over three seeds the INT8 and INT4 PLE files of the same decoder are level on every suite (largest gap 0.6 points). The Wave D sentence that H3-QAT-8 "has the best math of any quantized file measured in this project" described one seed and is superseded by this table. The 1.31 GiB the INT8 table costs buys nothing measurable here.
- **No pairwise difference among the three 5.3 to 5.7 GiB files is detected.** H3-QAT-4 has the highest mean on math and MMLU-Pro and every point estimate against the Arm B hybrid INT4 is positive, but every interval includes zero, as do all four against W4-4. This is "inconclusive" on which is best, not a win.
- **Screening heuristics of the directive (math about 56, MMLU-Pro about 64, boxed about 90, resident at most 6.0 GiB with INT4 PLE):** H3-QAT-4 meets all four over three seeds (56.4, 64.6, 90.7, 5.97). W4-4 is under on math and boxed (55.3, 88.7); the Arm B hybrid INT4 is under on math and MMLU-Pro (53.8, 62.8).
- **Against stock.** The trained files gain on strict math (mostly through valid boxed answers: stock's relaxed math is 60.0 against 56.7) and on tool use, and lose 4.7 points of MMLU-Pro with an interval excluding zero. That loss is the cost to state beside any size claim.
- **Limits.** One training run per lineage; three inference seeds on the same 710 prompts, so the intervals cover prompt and sampling variation and not training variation; contrasts are uncorrected across four suites and seven pairs, and the two that exclude zero within the quantized set (H3-QAT-8 over Arm B hybrid INT8 on MMLU-Pro and BFCL) would not survive a Holm correction across them.

### Decision
- **Confirmation candidate: H3-QAT-4** (`h3_qat_ple_int4`: gate/up at affine INT3 g=32 trained on the published grid, attention and down at W4 g=64, PLE INT4; 5,914,469,108 bytes, `model.safetensors` sha256 `83f8829e...d0a3`, decoder 3.879 bits per weight). Reason: the only file meeting all four screening heuristics, highest mean on math and MMLU-Pro, 0.17 GiB under the four-bit control. It is not shown to be better than W4-4 or the Arm B hybrid INT4; W4-4 stays the comparative control and the Arm B hybrid INT4 the smaller alternative.
- **H3-QAT-8 is dropped** as a candidate (same behavior, 1.31 GiB larger). W4-8 seeds 1 and 2 are not run: the INT8 width is no longer in contention.
- The model freeze of Dec 9 is not declared by this entry.

### Spend
- **Wave E line: `$2.35` of `$4.50`** (`$1.54` + `$0.81`). **Hugging Face this session: `$17.31` by run times, leaving about `$35.10`.** Modal unchanged.

### Verification
- `python -m pytest tests/edgethink/ -v -p no:cacheprovider > logs/latest.log`: **1360 passed, 2 skipped** on `2aec490b`. No code has changed since.
- Scoring: `combined_deploy_21c3.py score-710 --completions <run dir>/<target>_seed<N>.completions.jsonl --eval-dir artifacts/deploy_22f/<target>_seed<N> --label <target>_seed<N> --out logs/23e/scores/<target>_seed<N>.json`; `score_bench_22f.py pool` with seven arms of three seed directories each and eight contrasts, `--out logs/23e/three_seed_contrasts.json`.

### Open
- The Marlin fallback of Arm B (`arm_b_marlin_ple_int8`) has seeds 1 and 2 scored locally and no seed-0 directory, so it is absent from this pool.
- The B200 smoke driver packs only Arm B targets from the Volume; it needs an H3-QAT target before Section 11 can run on the chosen candidate.

## 2026-12-07 — Post-Wave-E directive: preservation and contrasts (A), hardware (B), Google's W4 QAT (C), Wave F pilot (D), CPDI feasibility (E)

*Commits `4b8d22c3` and `976cddef` (memory demo), `7a3ffc75` (Google QAT target), `405c0488` (Wave E verification), `b4206852` (CPDI feasibility), `c52fff77` (guard fix), `f3533e6f` (Wave F pool, mining job and proposal), and the commit that carries this entry. Written at about 20:30Z. No job running. No training was launched, nothing was published, `final_review` stays false.*

H3-QAT-4 stays the locked fallback (`model.safetensors` `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`, served decoder `441ddfb2...7dfe`).

### Rules tip
- Halo's `competition` branch moved the cutoff to **Dec 13, 11:59 PM PT (Dec 14, 07:59 UTC)**; judging Dec 14-20, winners Dec 21. Our internal Dec 9 freeze is unaffected. `base_commit` is not moved.

### A. Preservation and paired three-seed contrasts ($0)
`python scripts/edgethink/wave_e_verify.py hashes` and `... contrasts`; outputs `logs/23e/wave_e_verify_hashes.json`, `logs/23e/wave_e_verify_contrasts.json`.

| Artifact | SHA-256 | Bytes | Durable copies (remote listing) |
|---|---|---|---|
| conv_w4_23 master (pre-Wave-D) | `acb4226fb2416cbc4b5748367d495876765b3a37fb28c3cda50af6d7b18c9b55` | 7,780,467,752 | bucket `conv_w4_23/train/`; Volume `masters/conv_w4_23/`; both `checksums.json` agree |
| fixed affine W3 grid | `3049efa31c09ab22df4f730dbdecd90fe020cbcb9cd14d419d2aab4e4f7784bc` | 206,461,424 | bucket `conv_w4_23/wave_c/calibration/`; Volume `b200_smoke_23/inputs_h3_qat_23/` (not under `masters/`); local copy re-hashed |
| H3-QAT master (post-Wave-D) | `c109dac12f1c4f587287b9bad03594c80b38696b317ac5ca134e9e79e139bc34` | 7,780,467,752 | bucket `h3_qat_23/train/`; Volume `masters/h3_qat_23/`; both `checksums.json` agree |
| served decoder digest (not a file hash: `named_digest_sha256` over the 258 decoder linears' BF16 bytes) | `441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe` | n/a | in the training record and every deploy and verify record |
| packed H3-QAT-4 (INT4 PLE) | `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3` | 5,914,469,108 | **one copy**: Volume `checkpoints/packed_23e_h3_qat_ple_int4/` with `SHA256SUMS`; three independent packs gave the same sha |
| packed H3-QAT-8 (INT8 PLE) | `05527eaebebadebc6dca9a28317fc0720ecff0cba383f54582cac0e839c34c1f` | 7,323,755,252 | **none**; rebuildable (two packs gave the same sha) |

- Remote presence is by listing and by the small checksum records written when the copies were made; no multi-GB remote file was re-hashed. Bucket: **68.234 GB** decimal (sum of `hf buckets ls -R`, 1,343 files), under the 82.5 GB guard.
- New namespaces for any later run (none created): bucket `wave_f_23/`, `cpdi_wave_f/`; Volume `masters/wave_f_23`, `runs/cpdi_wave_f_*`. No collision with existing prefixes. (The Wave F pilot of this entry wrote to `wave_f/pilot/`, also new.)
- **Method:** each problem averaged over its three seeds per file, paired differences, problems resampled 10,000 times (the existing `paired_bootstrap_rate` and tokens-per-correct helpers; the new script replays the same draws and refuses a replay that does not reproduce the stored interval). Two-sided bootstrap p; **Holm over 4 contrasts x {strict math, IFEval, MMLU-Pro, BFCL} = 16 tests**; all other metrics uncorrected. Non-significance is not equivalence: no equivalence margin was set.

H3-QAT-4 minus base, points (tokens for TPC), 95% interval, Holm p for the family:

| metric | vs W4-4 | vs Arm B hybrid INT4 | vs H3-QAT-8 | vs stock BF16 |
|---|---|---|---|---|
| strict math | +1.1 [-3.3, +5.6], 1.0 | +2.7 [-1.8, +7.1], 1.0 | +0.4 [-2.9, +3.8], 1.0 | +5.3 [+0.2, +10.4], 0.55 |
| IFEval | -0.6 [-3.5, +2.3], 1.0 | +1.7 [-2.1, +5.6], 1.0 | +0.6 [-2.1, +3.5], 1.0 | +1.7 [-2.1, +5.4], 1.0 |
| MMLU-Pro | +0.3 [-2.9, +3.5], 1.0 | +1.8 [-1.7, +5.3], 1.0 | -0.1 [-3.2, +2.9], 1.0 | -4.7 [-8.1, -1.4], 0.10 |
| BFCL | -0.2 [-1.9, +1.5], 1.0 | +1.0 [-0.2, +2.5], 1.0 | +0.2 [-1.3, +1.7], 1.0 | **+7.9 [+4.6, +11.3], 0.003** |
| relaxed math | +1.1 [-3.1, +5.3] | +2.0 [-2.2, +6.2] | +0.2 [-3.1, +3.6] | -3.3 [-8.0, +1.3] |
| boxed-valid | +2.0 [-1.3, +5.3] | +0.7 [-2.9, +4.4] | -0.2 [-3.3, +2.9] | +13.6 [+8.4, +18.9] |
| truncation | -2.0 [-5.3, +1.1] | +0.4 [-2.9, +3.8] | +0.4 [-2.4, +3.3] | +2.7 [-0.4, +5.8] |
| strict TPC | -214 [-903, +502] | -449 [-1155, +225] | -83 [-604, +450] | -207 [-969, +563] |
| relaxed TPC | -213 [-898, +460] | -361 [-1025, +279] | -57 [-562, +465] | +763 [+178, +1497] |

- **Correction to Wave E part 1:** its "MMLU-Pro -4.7, interval excluding zero" and "math +5.3" against stock BF16 were uncorrected. Under Holm across this family only the BFCL gain survives (p 0.003); MMLU-Pro is p 0.10 and math p 0.55. Within the quantized files no contrast is detected.
- **Serving (retrieved, nothing launched; one job each, RTX PRO 6000, frozen 64-prompt bench, three repeats):** H3-QAT-4 `c=1` **213.2 tok/s, 4.68 ms/token decode, TTFT 17 ms**; `c=32` 2,798 tok/s (SD 178), 1.99 GPU-s per strict-correct (SD 0.25). W4-4: 207.9 tok/s, 4.74 ms, 2,620, 2.13. Arm B hybrid INT4: 218.7, 4.57, 2,782, 2.08. Stock BF16: 117.2, 8.52, 1,613, 3.83. H3-QAT-8: not measured (its runs were `--no-bench`).

### B. Hardware validation
- **Modal B200 (`aa5b7fc0`/`f33bb259`):** the pack (`h3qat4_pack1`) and the smoke (`h3qat4_smoke1`, 19:16-19:23Z) had been launched by the previous session, whose client lost the stream; this session found them in the app's logs, fetched the Volume records and ran `compare`. A second pack launched here refused at its first line (the packed folder existed) after 26 s of CPU. No further Modal run.
  - GPU: NVIDIA B200, compute capability (10, 0), torch 2.13.0+cu130 built for sm_100, vLLM 0.32.0, image `halo:vllm-0.32.0-1.3.0`.
  - Packed file on the Volume = `83f8829e...d0a3`, the RTX file; verify-packed 258/258, decoder `441ddfb2...7dfe`.
  - Dispatch: `HummingLinearKernel` on `gate_up_proj` (42), `MarlinLinearKernel` on qkv/o/down (126), PLE `CompressedTensorsEmbeddingWNA16Int`; vLLM's `prefers_humming` is false on sm_100, yet the asymmetric 3-bit group dispatched to Humming as required. Humming did not fail on sm_100, so the Marlin fallback was not run.
  - Finite log-probs; 8/8 identical greedy continuations and top-1 agreement 0.990 over 1,520 positions against the RTX probe (mean |dlogprob| 0.096); weights 5.97 GiB; load 198 s; `c=1` 4.55 ms/token; 32 prompts x 1,024 tokens 1,773 tok/s (probe protocol, not the frozen bench).
  - Cost: **$0.97** billed for the app in the 19:00Z hour, under the $1.50 cap.
- **HF allocation-constrained demo (`memory_demo_23f.py`, job `6b1709a3...`, $0.38):** packed in the job, required file `83f8829e...` and decoder `441ddfb2...` (both matched). vLLM held to a share of the 95.59 GiB card, `max_num_seqs` 32, `max_num_batched_tokens` 4,096. **Allocation-constrained on a 96 GB RTX PRO 6000; not a run on an 8 or 12 GB consumer GPU.**

  | budget | max_model_len | weights (vLLM) | KV reserved | KV tokens | vLLM's admitted concurrency | device used after load / sampled peak | `c=1` ms/token | offered `c=32` x 1,024 tok |
  |---|---|---|---|---|---|---|---|---|
  | 12 GiB | 16,384 | 5.73 GiB | 5.08 GiB | 142,621 | 8.7 at 16,384 | 12,369 / 12,777 MiB | 4.51 | 5,336 tok/s |
  | 8 GiB | 4,096 | 5.73 GiB | 1.10 GiB | 20,493 | 5.0 at 4,096 | 8,295 / 8,703 MiB | 4.37 | 4,075 tok/s (queued) |

  - **The budget does not bound the device:** the sampled peak is 0.49 GiB over 12 GiB and 0.50 GiB over 8 GiB (CUDA contexts and load transients outside vLLM's accounting). So the file serves in about 8.5 GiB of device memory at a 4k context; fitting inside a physical 8 GiB card is not shown.
  - vLLM reports 5.73 GiB of weights here and 5.97 GiB in the Wave D/E probes of the same file under the evaluation server's settings; the difference is not explained by this run.
  - Baselines not run inside the cap: stock BF16's 15.36 GiB resident weights exceed both budgets by arithmetic; W4-4 (6.18 GiB) would need its own pack.

### C. Google's official W4 QAT comparator (job `6b170a55...`, $0.95)
- **Audit:** one earlier run (job `6b1132d6...`, 2026-12-03): the same revision `6cd26aaa2357fb2bad8c51699a7558a4d1a965bb`, the frozen seed-0 request file byte for byte (`138ca5da...2eb7`), the same image, flavor, sampling and client. Matched on protocol, not bit-exact (batched sampling at c=96), and it never measured serving or resident memory, so it was rerun on the same protocol with both. Format: compressed-tensors int4 symmetric g=32 on the 258 decoder linears plus the 85 per-layer projections and gates; PLE, `embed_tokens` and an untied `lm_head` in BF16; 11.51 GB file. Not gated, Apache-2.0.
- "Stock W4 (Marlin, INT8 PLE)" in the Wave E table is our own W4 g=64 snap of stock (`stock_w4_marlin_ple_int8`), not Google's file. RUN_LOG line 3496's "Google's QAT ... ran on H200" is wrong; the job record says rtx-pro-6000.
- **Seed 0 (this run; Dec 3 run in brackets):** strict math **38.0** (35.3), relaxed **58.7** (58.0), boxed-valid 62.0 (53.3), truncated 8.7 (13.3), IFEval **81.3** (83.8), MMLU-Pro non-math **65.4** (64.2), BFCL **82.5** (83.8); tokens per strict-correct 10,257, relaxed 6,644; retrospective A@1024/2048/4096 = 6.0 / 18.0 / 31.3 (strict-correct within N tokens of an unconstrained 8,192-token run; not forced-budget generation). One completion of 710 flagged collapsed.
- **Memory and serving:** 11.32 GiB resident weights (vLLM), Marlin only; `c=1` 178.3 tok/s, 5.52 ms/token, TTFT 17 ms; `c=32` 2,420 tok/s (SD 207), **3.47 GPU-s per strict-correct** (SD 0.70), 2.35 per relaxed-correct.
- **H3-QAT-4 minus Google QAT, seed 0 only (95% interval over problems, uncorrected; not mixed with three-seed means):** strict math **+18.7 [+11.3, +26.7]**, relaxed math -1.3 [-8.0, +5.3], boxed-valid +28.7 [+20.7, +37.3], A4096 +14.0 [+6.7, +21.3], tokens per strict-correct -3,821 [-6,355, -2,149], relaxed TPC -283 [-1,270, +703], IFEval +0.6 [-5.6, +6.3], MMLU-Pro -2.9 [-8.8, +2.5], BFCL **+6.3 [+1.3, +11.3]**.
- **Reading:** the strict-math gap is answer-format adherence (boxed-valid 90.7 against 62.0), not reasoning: on relaxed math the two are level. H3-QAT-4 is about half the resident weight (5.97 against 11.32 GiB), 20% faster at `c=1`, and better on BFCL; Google's file is 2.9 points higher on MMLU-Pro (interval includes zero).

### D. Wave F bounded data pilot (job `6b17120a...`, $0.71; no training)
- **Pool (140, `artifacts/wave_f/pilot_pool.jsonl`, sha `e5e53d6f...3808`):** math 70 (35 unused DeepScaleR rows, 35 MATH train level 4-5) and knowledge 70 (ARC-Challenge 25, QASC 15, OpenBookQA 15, SciQ 15), train splits only, rendered exactly like the frozen queue (native Gemma-4 template, thinking on; a test checks byte identity with frozen dev_math and MMLU-Pro prompts).
- **Decontamination (`logs/wave_f/decontam_report.json`):** 840 candidates screened, 62 removed. Exact, normalized, 13-gram (`data.dedup`) and a 5-word-shingle near-duplicate check against the frozen 710, the H3-QAT screen, the training mix (17,970 user texts; 42 removed), public MMLU-Pro test (12,032 rows; 8 removed), IFEval, BFCL v3, and MATH-500 / AIME 2024-26 (2 + 4 removed). **Sealed sets:** no isolated fingerprint procedure exists. The check ran with the project's existing `data.dedup` procedure over the copies in `artifacts/training_mix/eval_prompts/` (outside `reference/`), code-only, writing counts and ids; nothing under `reference/` was read. If that does not meet the directive's bar, record the sealed check as **unresolved**. Paraphrases and MMLU-Pro's upstream sources are not covered.
- **Licences:** DeepScaleR MIT (underlying competition problems not cleared), MATH MIT, ARC CC BY-SA 4.0 (share-alike), QASC CC BY 4.0, OpenBookQA unresolved ("unknown" on the Hub card), SciQ CC BY-NC 3.0 (not F1-eligible without approval); corrective targets would be Gemma outputs (Gemma terms to check before publishing).
- **Partner APIs:** `BASETEN_API_KEY`, `OPENROUTER_API_KEY`, `NEBIUS_API_KEY`/`NEBIUS_API_TOKEN` unset; no `.env`. Nothing called.
- **Measured yield (`logs/wave_f/mining_score.json`):** stock BF16 68.6% strict / 73.6% relaxed, H3-QAT-4 72.9% / 72.9%. **Type I (stock right, H3-QAT-4 wrong): 10 of 140 (7.1%, Wilson 95% [3.9, 12.7]); Type II (the reverse): 11.** Knowledge: 1 Type I and 1 Type II of 70 (both 87.1%). Math: 9 and 10 of 70. Corrective targets surviving the screen (finished, one thought block, length caps, short final answer, no loop): **4 of 140 (2.9% [1.1, 7.1])**, 3 math and 1 knowledge; screen reasons on the 10: long final answer 6, over token cap 2, loop 1.
- **Reading:** discordance is symmetric (10 against 11), so one sample per model finds no asymmetric gap for corrective data to close on these sources; Type-I items are as likely sampling noise as capability gaps, and in any case do not establish quantization causality (the lineages differ). The knowledge deficit H3-QAT-4 shows on MMLU-Pro (-4.7 against stock, Holm p 0.10) does not appear on ARC/QASC/OpenBookQA/SciQ, which are too easy to expose it.
- **F0/F1 proposal (`configs/edgethink/wave_f_proposal.json`):** both arms from `c109dac1...bc34` on the fixed W3 grid with Wave D's recipe (lr 2.5e-6, 250-step cosine, 18 warmup, weight decay 0, header masking, PLE frozen, pause at 125); 2,000 rows each, F1 = corrective + matched replay, F0 = the same replay + token-matched `shortest_natural_sft`; held-out Type-I split and the frozen 710; promotion only on F1-F0 >= +2.0 on MMLU-Pro or relaxed math and >= +5.0 on held-out Type I with retention floors; data gate >= 800 eligible rows. **Cost at the measured eligible yield (2.9%):** about 43,700 prompts for 1,000 targets (about $49 of mining by the proposal's formula), more than the about 12,500 licence-eligible prompts the sources hold; even unscreened (7.1%) about 17,500 prompts (about $20). Training 2 x $2.71, seed-0 eval 2 x $0.89, confirmation 2 x $0.81 add $9.02. **Not feasible before Dec 9 as specified.**

### E. CPDI feasibility (CPU, $0; `scripts/edgethink/cpdi_feasibility.py`, `configs/edgethink/cpdi_feasibility.json`, `logs/cpdi_feasibility/`)
- Original keeps the master's within-bin residuals; Centered sets each W3 weight to its snapped value (residual 0); CPDI adds a seeded U(-0.5, 0.5) bin dither that preserves every code. Codes, scales, zero points and the snapped decoder are identical across the three.
- **Protocol A (pre-Wave-D master `acb4226f...`, grid `3049efa3...`; W4 masters byte-identical across arms): step-0 parity holds** (one hybrid digest, required to equal `1aa88e95...8adb` in-job; 0 W3 code mismatches). The arms are identical at step 1; W4 can diverge only after the first W3 code an arm flips differently, so the log dates first divergence of W3 codes, W4 masters and W4 scales separately.
- **Protocol B (packed-only):** the pre-Wave-D packed H3-Affine file was never stored; it must be re-packed and matched to its recorded sha (H3-Affine-4 `4828e06b...b9da`; -8 `4ef3e617...2f7a`) first. **W4 parity under live scale recomputation is exact:** over all 32,638 finite bf16 absmax values the repo's quantizer can produce, re-absmaxing the dequantized weights reproduces scales, codes and bytes (codes are [-7, 7]; 14 of 128 bf16 mantissas would fail by one ulp but the quantizer never emits them). W3 parity is exact by construction. **But parity does not carry learning:** with zero residual no W4 weight crosses a bin until its update passes half a bin and every |code| = 7 element ties for the absmax (synthetic update: 0 W4 code flips against 8,813 for Original). B therefore needs a positive control: `A_orig` must reproduce Wave D (step-0 digest, held-out loss within 0.005 of 0.3859, W4 scale-change rate in [8.7%, 34.8%], seed-0 math >= 53.0 or MMLU-Pro >= 61.8), else B is "inconclusive".
- **Costs (HF h200 training, HF RTX eval, Modal CPU copies):** Protocol A $13.05 base, $15.48 with gated seeds; Protocol B $13.41 base, $19.61 with gates; both $22.44 base (shared `A_orig`), $30.26 with gates. Includes $0.75 of Modal Volume copies per protocol. Bucket headroom (14.3 GB) holds at most one 7.78 GB master at a time: arms run sequentially.

### Spend
- **Hugging Face this directive: $2.04 of the $4.10 authorized** (B $0.38 of $0.60; C $0.95 of $1.50; D $0.71 of $2.00), by run times at $2.75/h. Session total by run times $19.35. Against the directive's pre-freeze figure ($19.10 before these tasks): **about $17.06 left**, with the $16 validation ring-fence and $20 reserve untouched.
- **Modal this directive: $0.97** billed for the B200 smoke app (cap $1.50), which the previous session had launched; nothing else. **Discrepancy to resolve:** the billing report gives $166.20 billed since Nov 25 ($12.75 on Dec 7, of which $10.46 is the 03:00Z CPDI-sweep hour). Against the $200 credit the run log uses, that is $33.80 left, only $3.80 above the $30 reserve, while the directive assumes about $14.88 pre-freeze. Until the billing page confirms the balance, treat Modal headroom as about $3.80.
- Bucket 68.234 GB.

### Verification
- `python -m pytest tests/edgethink/ -v -p no:cacheprovider | tee logs/latest.log`: **1439 passed, 1 failed, 2 skipped** on `b4206852` with the Wave F files present; the failure was `test_mixed_precision.py::test_the_locked_grid_is_not_what_this_helper_changes`, tripped by `cpdi_feasibility.py` (a diagnostic importing the digest helper) and a doc string in `wave_e_verify.py`; fixed in `c52fff77` (diagnostic listed, string reworded), and that test file with the two new suites passes (69 passed). New suites: `test_memory_demo_23f.py` 11, `test_google_qat_23f.py` 6 (with the bench and Wave C suites 149), `test_wave_e_verify.py` 13, `test_cpdi_feasibility.py` 16, `test_wave_f_mining.py` 27.
- `gate12_probe.py check-env`: 13 passed; the one failure is the host's missing `whitehalo` install (no repository check).
- Scoring: `combined_deploy_21c3.py score-710` into `logs/23f/scores/google_qat_w4a16_seed0.json` (and `_dec3.json` for the earlier run), `score_bench_22f.py serving` into `logs/23f/scores/google_qat_w4a16_plain.serving_scored.json`, `score_bench_22f.py pool` into `logs/23f/google_qat_seed0_contrasts.json`, `wave_f_mining.py score` into `logs/wave_f/mining_score.json`, `modal_b200_smoke_23.py compare` into `logs/23e/b200_compare_h3qat4_smoke1.json`.

### Open
- Packed H3-QAT-4 has one durable copy (Modal Volume); H3-QAT-8 none. Copying the INT4 file to the bucket would add 5.9 GB (headroom 14.3 GB) and Modal copy cost.
- Ruff is not installed on this workstation; no in-image lint of the new files.
- Modal balance as above.

## 2026-12-08 — Wave G Phase 1: fallback copy, Baseten preflight, 180-question adaptive student pilot with teacher corrections

*Commits `fb92cd8d` to `061b00da` (rollout driver, protocol, Baseten preflight and teacher client, pool and verifier, scoring) and the commit that carries this entry. Written at about 01:00Z on Dec 8. No job running. No training, scaled generation, G0/G1, offline GRPO or CPDI was launched; nothing published; `final_review` false.*

### State
- `work` at `061b00da` before this entry, pushed to the private origin. H3-QAT-4 unchanged as the fallback; lineage hashes as recorded in the previous entry (all full SHA-256 there).
- Owner-confirmed Modal balance $47.81 supersedes the arithmetic of the previous entry. Modal billing shows no charge since Dec 7, 20:00Z.
- HF bucket 68.376 GB decimal (sum of `hf buckets ls -R`, 1,405 files); with the new private model repository (5.91 GB) about 74.3 GB of private storage, under the 80.0 GB stop.

### Fallback copy (`logs/wave_g/fallback_backup_verify.json`, passed)
- Private model repository `johannn05/edgethink-h3-qat-4-fallback` (revision `1f04a171...` plus two report files), created private before any upload; anonymous API and file requests return 401.
- Uploaded from the rollout job right after its pack passed the gates (served decoder `441ddfb2...7dfe`, file `83f8829e...d0a3`), 17.7 s, at no extra job time.
- Verified locally: `model.safetensors` 5,914,469,108 bytes, LFS SHA-256 `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`; every other file downloaded and re-hashed, all eight shared files equal to the Modal Volume copy's `SHA256SUMS`; quantization groups intact (gate/up INT3 asymmetric g=32; q/k/v/o/down INT4 symmetric g=64; `embed_tokens_per_layer` INT4 symmetric g=128). Two durable copies now: Modal Volume and the private repository. Modal spend for this: $0.
- **Memory accounting (vLLM "Model loading took", h3_qat_ple_int4, measured):** 5.97 GiB at `max_num_batched_tokens` 16,384 (offline probes, RTX and B200); 5.81 GiB at 8,192 (`vllm serve` evaluation servers, again in this job); 5.73 GiB at 4,096 (memory demo). The about 5.645 GiB "base" is an extrapolation from these three, not a measurement. Compare memory only at identical settings.

### Baseten (`logs/wave_g/baseten_preflight.json`)
- `BASETEN_API_KEY` present (45 characters); never printed; no output or log contains it (checked by search).
- **Model APIs operational.** `https://inference.baseten.co/v1`; `deepseek-ai/DeepSeek-V4.1-Flash` $0.30 / $1.20 per million input / output tokens, `deepseek-ai/DeepSeek-V4-Pro-0813` $1.32 / $3.96 (live model list, equal to baseten.co/pricing). Reasoning arrives in `reasoning_content`; `max_tokens` caps reasoning plus answer.
- **Sandboxes operational, not network-isolated.** Halo's `BasetenSandbox` does not import on this host (transformers `hub_kernels`, POSIX `resource`), so its REST calls were repeated with `requests`; `halo/` untouched. Probe: HTTP egress through a proxy works (direct TCP to 1.1.1.1:443 fails), no secret-named environment variables, uid 0, 1 vCPU / about 4 GB, deleted (TERMINATED after about 17 s). Unsafe for untrusted code that must not reach the network; Phase 1 verification ran locally with deterministic code.
- **Terms.** Baseten: outputs are customer content (section 6.1), no training on customer content (6.3); nothing on using outputs to train other models or on redistributing them; 4.3(e) bars building a competing product. DeepSeek's own platform terms allow distillation (4.2) and require AI-content disclosure (8.1), but govern DeepSeek's API, not Baseten. **Use of teacher outputs for training and their redistribution remain owner decisions;** grant expiry and coverage are not documented (balances owner-confirmed).
- Usage: preflight Model APIs $0.0000828; Sandbox at most about $0.001 (about $0.0025 with a one-minute minimum). Teacher pilot below.

### Data (`configs/edgethink/wave_g_pool.json`, `logs/wave_g/decontam_report.json`)
- **Pilot 180** (`artifacts/wave_g/pilot_180.jsonl` `8faad5bc...c4db`, requests `12caff64...1fab`): STEM 90 from `TIGER-Lab/WebInstruct-verified@3e8a350b` (chemistry 30, engineering 24, physics 24, economics 12; 77 numeric, 5 integer, 8 MCQ); math 90 from Big-Math-RL-Verified via the `open-r1/Big-Math-RL-Verified-Processed@c79efbb6` mirror (the original is gated for this account; 60 incl. 15 substitutes, `llama8b_solve_rate` verified as a 0-1 fraction, band 0.15-0.65, benchmark-derived sources math/amc_aime/omnimath/harp/gsm8k excluded), MATH L5 train 20, B1-600 all-wrong prompts 4 (only 4 of 18 qualifying survive decontamination; prompts and gold only). SuperGPQA not used (evaluation benchmark, no train split).
- **Engineering is partly relabelled:** WebInstruct's own Engineering category had about 66 eligible rows; a registered keyword rule moved Physics/Chemistry/Business rows into engineering, and some are introductory physics. Provisional; to be decided before scaling.
- **Validation 160** (80 STEM, 80 math; `validation_160.jsonl` `96cd87dc...112e`, registration `3fcb3afa...952c`): partition by `sha256("edgethink/wave_g/partition/v1:" + normalized text) % 100` — pilot [0, 34), validation [34, 67), future scaled candidates [67, 100). Not evaluated in this phase.
- **Decontamination:** 974 candidates, 89 removed fail-closed (exact, normalized, 13-gram, shingle near-duplicate, numbers-and-operators skeleton) against the frozen 710, the 144-item screen, 24,667 prior training texts, public MATH-500 / MATH test, public AIME 1983-2026, Omni-MATH, MMLU-Pro test and validation, IFEval, BFCL, WebInstruct's test split. **Sealed reference set: unresolved** — `wave_g_sealed_check.py` (tested on dummy fixtures only; returns keep/exclude and counts) must be run by the owner. The sealed copies under `artifacts/training_mix/eval_prompts/` were not read; one directory listing showed their file names.
- **Licences:** WebInstruct (Apache-2.0 card; questions re-crawled from homework sites, redistribution not cleared; "verified" is agreement of Gemini answers with a crawled answer, not proof), Big-Math (Apache-2.0 on the original; the mirror has none; scraped constituents not cleared), MATH train MIT, DeepScaleR MIT (constituents not cleared). Every row carries `redistribution_cleared: false`. **No training may use these until licensing and the sealed check are resolved.**

### Student rollouts (job `6b174b4fee3e16bc21b2a6f8`, rtx-pro-6000, 616 s, $0.47)
- Registered before launch (`wave_g_rollouts.LIMITS`): 180 questions; 2 + 2 attempts; diagnostic at most 20 x 4; at most 4,177,920 generated tokens; 35-minute limit ($1.60 worst case); 120 s shutdown buffer. Temperature 1.0, top-p 0.95, top-k 64 (the frozen evaluation's), max tokens 4,096 STEM / 6,144 math.
- Pack gates passed (decoder `441ddfb2...7dfe`, file `83f8829e...d0a3`); Humming + Marlin; server ready at 325 s.
- Generated: round 1 360 requests, 772,710 tokens, 152 s (5,089 tok/s); round 2 132 requests (66 questions), 378,325 tokens, 77 s; diagnostic 32 requests (8 questions), 157,093 tokens, 45 s. 0 failed requests. Total 1,308,128 tokens.
- In-job routing equal to the local re-grade: done 106, expand 66, teacher 8.

Locally re-graded (`logs/wave_g/student_score.json`; accepted = verified answer and every trace check):

| | all | STEM | math | chemistry | engineering | physics | economics |
|---|---|---|---|---|---|---|---|
| round-1 attempt accuracy | 66.7% (240/360) | 50.0% | 83.3% | 63.3% | 39.6% | 35.4% | 66.7% |
| round-1 pass@2 | 74.4% | 61.1% | 87.8% | 70.0% | 58.3% | 45.8% | 75.0% |
| both round-1 attempts correct | 58.9% | 38.9% | **78.9%** | 56.7% | 20.8% | 25.0% | 58.3% |
| nontrivial on round 1 | 41.1% | 61.1% | 21.1% | 43.3% | 79.2% | 75.0% | 41.7% |
| expansion success, one correct | 16/28 | 11/20 | 5/8 | 1/4 | 8/9 | 2/5 | 0/2 |
| expansion success, zero correct | 5/38 | 4/29 | 1/9 | 0/7 | 2/10 | 2/11 | 0/1 |
| student-success yield (unique questions) | 73.3% (132/180) | 56.7% | 90.0% | 56.7% | 58.3% | 45.8% | 75.0% |
| correct attempts accepted as traces | 252/282 | 100/114 | 152/168 | | | | |
| mean tokens, correct / incorrect attempts | 1,961 / 3,121 | 1,630 / 2,424 | 2,185 / 4,586 | | | | |

- Round-2 rates are over the expanded questions only; no full-pool pass@4 is reported. Diagnostic: 4 of 8 math questions with no correct answer in four attempts were solved in attempts 5-8, so four failures do not establish a missing capability.
- Correct attempts rejected as traces: degenerate loop 16 (math), unit missing from the final answer 14 (STEM).

### Teacher corrections (`logs/wave_g/teacher_pilot1/`, Baseten Model APIs, V4.1-Flash)
- 48 questions with no accepted student attempt; teacher saw only the question (and lettered options), never the gold; temperature 0.6, max tokens 8,192, concurrency 4, cap $0.90.
- 48 sent, 48 succeeded, 0 truncated; 5,408 prompt + 96,110 completion tokens; **$0.1170**.
- Verified answers matching the gold: 19 of 48; accepted after trace checks: **8** (5 math, 3 STEM). Rejections: wrong by the verifier 29 (physics 12, chemistry 10, engineering 4, math 2, economics 1), several distinct boxed answers in the reasoning 19, unit missing 13, loop 7.
- **The STEM verifier and the gold are both suspect.** Among the 29 mismatches: unit and notation equivalents rejected (50.7 mL against 0.051 L; 3.76 x 10^-7 m against 375 nm; approximation chains), rounding just outside 1% (1.7 kg against 1.68 kg), and probable gold errors where teacher and student agree with each other against the gold (197 hp against 110 hp; 505.5 km/h against 597.2; 1 atm against 2.17 atm; 3.86 x 10^23 against 4.04 x 10^23 atoms). This is not yet quantified: the independent review of these 29 did not complete (below).

### Acceptance and gates
- Accepted new examples with easily solved questions (both round-1 attempts correct) held to 25% by a salted-hash order fixed before outcomes: 13 of 100 easy kept, 32 harder student successes, 8 teacher corrections: **53 (29.4% of 180; STEM 27, math 26)**. Without the cap, unique verified questions: 140 (77.8%), dominated by easy math.

| Provisional GO criterion | Result |
|---|---|
| 1. unique verified question acceptance >= 45% | **29.4% after the easy cap** (77.8% before it) — fails, and under the 30% STOP line |
| 2. overall student-success yield >= 20% | 73.3% raw; 17.8% (32/180) for questions not easily solved |
| 3. >= 25% in a principal stratum | met (STEM 56.7%, math 90.0%) |
| 4. >= 35% nontrivial on round 1 | met overall (41.1%); math 21.1% — **math stratum excessively easy** |
| 5. no systemic formatting / verification / contamination / licensing failure | **fails**: STEM verification (units, notation, tolerance) and gold quality; sealed check and redistribution unresolved |
| 6. scaled economics fit | below |
| 7. <= 2 invalid derivations among 20 audited | **not tested**: the independent model review (sample `artifacts/wave_g/audit_20.jsonl`, 15 student + 5 teacher, salted-hash order) was stopped by the reviewing model's safety filter before reporting; no human review was performed |

The combined pipeline was exercised (student rollouts and teacher corrections), but the gate is not passed.

### Economics
- HF job $0.47: fixed part (setup, overlay, pack, gates, server load) about 325 s, about $0.25; generation 274 s, about $0.21 for 1.31 M tokens (about $0.16 per million tokens, $0.0012 per question for the adaptive schedule).
- Teacher $0.0024 per request; $0.0146 per accepted correction at this verifier.
- Per accepted example (53): $0.0111 all-in, $0.0062 marginal (student generation + teacher).
- At the measured post-cap acceptance (29.4%), 800 new examples would need about 2,700 candidates: about $3.2 of student generation over two jobs plus about $0.5 fixed, and about $1.8 of teacher requests. This projection holds only for the current source mix, which fails the gates; a revised pool changes it.

### Spend this phase
| Provider | Cap | Settled | Upper bound |
|---|---|---|---|
| HF Jobs | $1.80 | $0.47 (616 s at $2.75/h) | $0.47 |
| Modal | $0.25 | $0.00 | $0.00 |
| Baseten Model APIs | $1.00 | $0.1171 (teacher $0.1170 + preflight $0.0001) | $0.1171 |
| Baseten Sandboxes | $1.00 | about $0.001 | $0.0025 |

HF development remaining by run times: about $16.59 of the reported $17.06; reserves and validation allocations untouched.

### Proposal (`configs/edgethink/wave_g_protocol.json`, `configs/edgethink/wave_g_solver_spec.json`)
- G1/G0 configurations checked against Halo 1.3.0's declared fields (Wave D's 38 keys, lr 2.0e-6, effective batch 8, cosine, warmup 15 at 200 steps, weight decay 0, seed 42, `bf16_optimizer: true` (AdamWBF16), `max_length` 9,216, header masking, BF16-frozen PLE, pause at half and exact resume, separate W3/W4 mobility). Decoder-grid aligned, not PLE aligned (rollouts INT4 PLE, training BF16 PLE). Exposure matched in supervised tokens (within 2%) and updates; G0 rows chosen by a pre-registered salted-hash rule from `shortest_natural_sft`. G1 is not run under 600 verified rows; nothing is padded. A Wave G driver must parameterize `h3_qat_23.py`'s recipe, folders, master hash and its two different step-0 digests (`1aa88e95...` for the grid check, `441ddfb2...` for the start).
- Screen (proposed, against H3-QAT-4 seed 0): relaxed math >= 59.33, or MMLU-Pro >= 65.00 with the quantitative subset carrying at least half the gain, or relaxed TPC <= 5,850 with relaxed math >= 55.33; retention floors strict math 53.33, IFEval 78.75, BFCL 85.63, MMLU-Pro 60.00, boxed-valid 86.67, truncation <= 12; health, export parity, memory at identical settings, +3 items on the 160 partition with G1 - G0 not negative. Confirmation: seeds 1-2, paired bootstrap, Holm over 10 tests; G0 preferred on a tie.
- Costs (HF): through the screens $8.98, confirmation $3.17, total $12.15, plus data generation; the incumbent's validation baseline (seed 0 $0.49, three seeds $0.86) and H3-Affine-4 seeds 1-2 ($0.81) are included.
- Verified Solver and forced thinking budget: specifications only. Native Gemma-4 tool-call tokens identified; `rollout_max_thinking_tokens` reaches vLLM as `thinking_token_budget`, which needs `--reasoning-parser gemma4` on our server (absent today) — a 16-prompt smoke ($0.40) must confirm the field is accepted before the matched cutoff-vs-closure experiment ($2.52 seed 0).

### Recommendation
**Revise before scaling; do not scale this pool.** The student signal on quantitative STEM is real (61% of STEM questions nontrivial, 56.7% student-success yield, round-1 attempt accuracy 35-40% in physics and engineering), but the math stratum is too easy for H3-QAT-4 (Big-Math's 8B solve-rate band does not predict this model's difficulty), and STEM verification is not yet trustworthy. Before a second, small pilot: (1) math from a harder source or by a one-attempt H3-QAT-4 difficulty screen on the future-scaled partition; (2) a unit- and notation-aware numeric verifier and a gold-error screen, validated on the 29 mismatches by a reviewer; (3) the owner's sealed check; (4) owner decisions on WebInstruct/Big-Math redistribution and on training with Baseten-served DeepSeek outputs; (5) the 20-example audit completed. A revised 180-question pilot would cost about $0.50 HF and $0.15 Baseten.

### Verification
- `python -m pytest tests/edgethink/ -v -p no:cacheprovider | tee logs/latest.log`: **1590 passed, 3 skipped** (TRL not installed for one protocol check; two earlier skips).
- Scoring: `wave_g_score.py student --run-dir artifacts/wave_g_23/phase1/pilot1 --out logs/wave_g/student_score.json`; `teacher-items`; `wave_g_teacher.py --items artifacts/wave_g/teacher_items_pilot1.jsonl --out-dir logs/wave_g/teacher_pilot1 --cap-usd 0.90 --max-tokens 8192 --launch`; `wave_g_score.py combine ... --out logs/wave_g/pilot_yield.json`.

### Open
- Audit of 20 accepted examples and classification of the 29 teacher mismatches: packets in `artifacts/wave_g/audit_20.jsonl` and `artifacts/wave_g/teacher_mismatch_29.jsonl`, to be reviewed by a person or another process.
- Sealed check, licences, Baseten terms: owner.
- Ruff not installed on this workstation.

## 2026-12-08 — Wave G Phase 1B: sealed-checker repair, verifier v2, Pilot 2 on new sources, training driver; adaptive pipeline stopped

*Commits `59ccde8c` to `34432a10` and the commit that carries this entry. No training, scaled generation, G0/G1, RL or CPDI launched; nothing published; `final_review` false. H3-QAT-4 and both durable copies untouched.*

### A. Sealed checker (`afeb526e`)
- **Root cause:** `check()` read candidate text only from a precomputed `texts` field, which only `sealed_candidates.jsonl` carries; pool items (`pilot_180.jsonl`) have none, so all 180 were excluded as without text and no overlap was computed. The 8 null-`problem` rows were not the cause.
- **Fix:** explicit extraction by schema (`wave_g_candidates.py`): `problem`; MCQ `question` stem plus `options` (stem alone and stem with options both matched); first user turn of `messages`; `texts` rows. `text_sha256` is a hash of the raw upstream text, so 40 Pilot 1 rows (32 cleaned WebInstruct problems, 8 MCQ stems) verify only through `--source-texts`. Fail-closed reasons kept apart from overlap counts; reference coverage by format with a non-zero exit on an unparseable or textless reference file; output never holds reference text, ids, file names or fingerprints (tested by scanning for 5-word windows and hashes of fixture references).
- **The 8 null-`problem` WebInstruct records** are the 8 MCQ items, text in `question` (+ `options`); their raw text matches `text_sha256`, they appear in the request prompts, were generated (round 1, two in round 2), scored and counted (two teacher-accepted, one student-hard, five easy-dropped). **No reported Pilot 1 statistic changes.** `logs/wave_g/null_problem_reconciliation.json`.
- **Status: UNRESOLVED — candidate extraction failure in the owner's run.** Owner commands (PowerShell, repo root):
  - Pilot 1: `python scripts/edgethink/wave_g_sealed_check.py --candidates artifacts/wave_g/pilot_180.jsonl --source-texts artifacts/wave_g/sealed_candidates.jsonl --reference-dir reference --out logs/wave_g/sealed_pilot1.json` (expect 180 decided, `excluded_without_text` 0, `text_hash` verified 140 + with-source 40).
  - Pilot 2: same with `--candidates artifacts/wave_g2/pilot2_candidates.jsonl --source-texts artifacts/wave_g2/sealed_candidates.jsonl --out logs/wave_g2/sealed_pilot2.json`.
  - Final training rows: `--candidates artifacts/wave_g2/g1_training_rows.jsonl` (messages schema, unique ids) `--out logs/wave_g2/sealed_training_rows.json`; also run the item files that fed it.
  - Valid result: exit 0, `excluded_without_text` = `excluded_hash` = `excluded_id` = 0; only `excluded_overlap`/`overlap_by_level` measure contamination.

### B. Verifier v2 (`ef10b757`, `d951412a`)
- **The 29 disputed Pilot 1 answers** (`logs/wave_g/disputed_29_classification.json`, an automated solve, not human): A equivalent answer rejected by v1 14; B wrong alternative 0; C independently established wrong gold 10 (e.g. 110 hp should be 197 hp, the gold multiplied by 0.7457 instead of dividing; 597.2 km/h should be 505.5; a sign-flipped -11/5); D ambiguous 5; E 0. Quarantined: 15. Original and corrected golds preserved.
- **v2 numeric hierarchy:** exact; symbolic (unitless golds) via the locked grader; dimension-aware SI conversion with a tested table (pint not installed), incompatible dimensions rejected; significant-figure equivalence (within half a unit of the gold's last figure, or at most one figure coarser with enough figures); an item tolerance only when declared. Notation (e, x10^, \times, ·, Unicode minus, \text, {,}), approximation chains graded on the final quantity with every link agreeing, compound answers on the quantity with the gold's dimension. v1 kept (`verify_answer_v1`) and reproduces Pilot 1 exactly. Fixes v1's absolute 1e-12 slack, which accepted any answer for golds below about 1e-10. One later fix (`d951412a`, found on the Pilot 2 gold screen): identical unit text outside the table is the same unit.
- **Held-out check:** 44 Pilot 1 STEM attempts outside the 29, hand-labelled before running: v1 42/44, v2 43/44 on first run, 44/44 after the 1e-12 fix — made after seeing that set, so it is not fully independent for that rule. The 29 were development cases (v2 meets 24/24 of their A/B/C expectations, v1 10/24) and are not an accuracy estimate.
- **Pilot 1 re-scored (`logs/wave_g/pilot1_rescore.json`; original gate verdict stands):** student-success yield 73.3% -> 77.8% (STEM 56.7 -> 65.6, physics 45.8 -> 62.5); teacher correct 19 -> 32 of 48, accepted 8 -> 15; accepted after the easy cap 53 (29.4%) -> 68 (37.8%); conditional on the 165 unquarantined questions 41.2%.

### C. Sources (`86b82930`; `configs/edgethink/wave_g2_pool.json`, `logs/wave_g2/decontam_report.json`)
| source | revision | licence | provenance / solutions | eligibility |
|---|---|---|---|---|
| open-r1/OpenR1-Math-220k `default` | `e4e141ec` | Apache-2.0 | NuminaMath-1.5 (olympiads, cn_contest, inequalities, number_theory; amc_aime, aops_forum, olympiads_ref excluded); human source solutions; Math-Verify-confirmed DeepSeek-R1 traces exist (indices recorded, text not downloaded) | training allowed by card; scraped problems' third-party rights not cleared |
| nvidia/Nemotron-Science-v1 MCQ and RQA | `8c656d05` | CC BY 4.0 (attribution must note modification) | synthetic GPQA-style questions; gold = one GPT-OSS-120B sample's answer | gold not independently verified |
| nvidia/Nemotron-Post-Training-Dataset-v1 stem | `74e23eb6` | CC BY 4.0 | inspected, not used: MCQ only, keys in about 85 of 660 shards, about 1% quantitative, broken formatting in shards 20-80 | n/a |
- **Pilot 2: 137 candidates** (math 60: olympiads with R1 split 30, R1 all-correct 12, cn_contest 12, inequalities/number theory 6; chemistry 40; physics 34; engineering 3; economics 0 — the sampled data holds only 5 engineering items and no quantitative economics; nothing relabelled). Subject labels for MCQ by a keyword rule, 35/40 strict on a fresh hand-checked sample. 34 quantitative MCQs posed open-ended (gold = keyed option). Partition: pilot buckets [0, 34) only. Files: `pilot2_candidates.jsonl` `e8edd6da...621e`, requests `201262c1...0c60d`.
- **Decontamination:** 826 screened, 45 removed (Omni-MATH 3, Pilot 1 validation 2, prior training 8, internal duplicates 32); none against MATH-500 / MATH test, AIME 1983-2026, AMC, MMLU-Pro test and validation, IFEval, BFCL, frozen 710, 144 screen, GPQA, SuperGPQA, TheoremQA, SciBench. Sealed: unresolved.
- **Validation:** v1 (`96cd87dc...112e`) judged unsuitable (other sources, noisy STEM golds, relabelled engineering, conceptual economics, math too easy); preserved unchanged. **validation_160_v2** (`38d92699...6b52`, registration `cfcf06bd...d0ba`; math 80, chemistry 41, physics 35, engineering 4; buckets [34, 67)); its STEM golds carry the same single-model caveat. Not evaluated; the incumbent's baseline on it is still to be measured.

### D. Pilot 2 (job `6b176c5dee3e16bc21b3e045`, rtx-pro-6000, 680 s, $0.52)
- Registered: 137 questions, 2 + 2 attempts, diagnostic at most 20 x 4, at most 3,227,648 generated tokens, 21-minute limit ($0.96), 90 s shutdown buffer; frozen sampling (T 1.0, top-p 0.95, top-k 64), 4,096 / 6,144 tokens.
- Pack gates as before (file `83f8829e...d0a3`, decoder `441ddfb2...7dfe`); server ready 319 s; round 1 274 requests 786,638 tokens 163 s (4,842 tok/s); round 2 132 requests 510,464 tokens; diagnostic 80 requests (20 math questions) 398,248 tokens. 0 failed. Total 1,695,350 tokens.
- **First-attempt accuracy (attempt 0, v2):** all 71/137 (51.8%); chemistry 20/40 (50.0%, in the 35-65% band); physics 29/34 (85.3%, too easy); engineering 2/3; math 20/60 (33.3%) — olympiads where R1 split 5/30 (16.7%), olympiads R1 all-correct 8/12, cn_contest 5/12, inequalities/number theory 2/6.
- Pass@2 62.0% (STEM 75.3, math 45.0); both round-1 correct 46.0% (physics 85.3, math 23.3); nontrivial 54.0%. Expansion: one-correct 14/22 gained a correct attempt, zero-correct 5/44. Diagnostic: 1 of 20 math questions with no correct answer in four attempts solved in attempts 5-8 (Pilot 1: 4 of 8). Correct attempts accepted as traces 167/175 (loops 6, unit missing 2). Mean tokens correct / incorrect: 2,119 / 4,259 (math 3,153 / 4,787).
- **STEM gold screen (Baseten V4.1-Flash, independent solve, gold never sent; grading only):** 77 requests, $0.1229; agrees with the gold on 63 of 77; **14 STEM golds quarantined** (chemistry 10, physics 3, engineering 1).
- **Acceptance (`logs/wave_g2/pilot2_yield.json`), denominator the 137 registered:** student successes on confirmed golds 81 (59.1%; 59 easy, 22 not); existing worked solutions accepted for unsolved questions 11 of 42 (all STEM GPT-OSS solutions; the 30 unsolved math questions' NuminaMath solutions never box a final answer, so none verifies — the source's verified R1 traces were not fetched); teacher targets accepted 0 (training use not permitted). **Before the cap 92 (67.2%); after the 25% easy cap 44 (32.1%; 35.8% of the 123 unquarantined)**; easy fraction 64.1% before, 25.0% after.
- **Audit of 20 accepted solutions** (`artifacts/wave_g2/audit_20.jsonl`, salted-hash order, math student 9 / STEM student 6 / STEM existing 5): **INCOMPLETE.** The automated reviewer reported "10 of 20 ACCEPTABLE" and delivered seven rows before the reviewing model's safety filter stopped it (request `req_011ChoVo9Vkk9hkipXs642eK`); no human review. Delivered rows show the failure mode: right final answers with unjustified, contradictory or merely asserted derivations in current-student math solutions (`logs/wave_g2/audit_20_partial_review.json`). Pilot 1's audit packets remain unreviewed as well.
- **Native BasetenSandbox on Linux (the HF job): works.** `halo.environments.sandbox.baseten.BasetenSandbox` imported, one sandbox ran the fixed comparison program over 12 number pairs (agrees with the local check), closed, 3.3 s. The key was injected as an HF Jobs secret by name only.

### Go / no-go (registered targets)
| target | Pilot 2 |
|---|---|
| first-attempt accuracy 35-65% in primary hard strata | chemistry 50.0% yes; math 33.3% just under (olympiad R1-split cell 16.7%); physics 85.3% no |
| final verified acceptance >= 45% of registered | 32.1% after the cap (67.2% before) — no |
| student-success yield >= 20% overall | 59.1% (non-easy 16.1%) |
| >= 25% in a principal stratum | math 50.0%, STEM 66.2% — yes |
| easy share <= 25% of accepted | by the cap |
| >= 18/20 acceptable in the audit | not passed on the reported 10/20; formally incomplete |
| mandatory safeguards | sealed check unresolved; NuminaMath third-party rights and teacher-output use unresolved; STEM golds single-model (screened) |

**Verdict: STOP the adaptive expert-iteration pipeline as the source of G1 data.** The yield misses its target, physics is too easy, and the decisive finding is quality: half of the audited accepted solutions (by the partial automated count) reach the right answer with invalid reasoning, which answer verification cannot detect.

### Economics (measured)
- Pilot 2 HF $0.52: fixed about 319 s ($0.24), generation 340 s ($0.26) for 1.70 M tokens; Baseten gold screen $0.0016 per STEM item. Per accepted example after the cap: $0.0146 all-in, $0.0087 marginal.
- At 32.1% after the cap, 400 / 600 / 800 accepted examples need about 1,250 / 1,870 / 2,490 candidates: HF about $2.9 / $4.3 / $5.5, Baseten Model APIs about $1.1 / $1.7 / $2.2 — before the audit's quality loss, which would roughly halve usable rows.

### Spend this phase (caps: HF $1.00, Modal $0, Model APIs $0.35, Sandboxes $0.15)
| | settled | upper bound |
|---|---|---|
| HF Jobs | $0.52 (680 s) | $0.52 |
| Modal | $0 (billing shows nothing since Dec 7 20:00Z) | $0 |
| Baseten Model APIs | $0.1229 (gold screen; verifier work $0) | $0.1229 |
| Baseten Sandboxes | about $0.0005 (3.3 s, 1 vCPU) | $0.0025 |
- Remaining (arithmetic): HF development about $16.07; Modal competition-funded about $8.81 (owner figure); Baseten Model API credits about $99.76.
- Storage: bucket 68.42 GB (sum of the listing), under 80.0; separately, the private fallback repository 5.91 GB. The training driver now checks the bucket alone against 80 GB and the account's private storage (bucket plus repositories) against 95 GB.

### Training readiness (`5ee462c9`; `configs/edgethink/wave_g_g1.yaml`, `wave_g_g0.yaml`, `wave_g_training_plan.json`)
- `wave_g_train.py` parameterizes `h3_qat_23.py` without changing it: start master `c109dac1...bc34` (bucket `h3_qat_23/train/`, never overwritten), grid check digest `1aa88e95...8adb` passed to `load_start`, start step-0 digest `441ddfb2...7dfe` passed to `start_hybrid` (both confirmed in Wave D's train report), affine grid `3049efa3...84bc`, dataset SHA re-checked in the job, output `wave_g_23/<tag>`, W3 and W4 mobility at pause and end, grad norms, exposure from the in-run counter against the offline count (within 0.5%), export parity through Wave C's eval job. Dry run only; it refuses now (no dataset locked).
- G1/G0 recipes: Wave D's 38 Halo keys; learning_rate 2.0e-6, max_steps 200 (or 150), warmup 15, eval_steps 40, save_steps 100 (pause), max_length 9,216, `bf16_optimizer: true`; G0 identical but the dataset (`match-g0`: same replay rows, salted-hash `shortest_natural_sft` rows per stratum and token-quantile bin, supervised tokens within 2% or no G0). Counter check: 1,185.4 supervised tokens per row offline against Wave D's in-run 1,195.5.
- Seed-0 screen (counts against H3-QAT-4 seed 0: strict 85, relaxed 86/150, IFEval 131, MMLU-Pro 150/240, BFCL 142, relaxed TPC 6,361): positive if relaxed >= 89, or MMLU-Pro >= 155, or relaxed TPC <= 5,852 with relaxed >= 86 and strict >= 85; retention IFEval >= 127, BFCL >= 138, strict >= 82, MMLU-Pro >= 144, boxed >= 130, truncated <= 18; health, file size 5,914,469,108 B, load 5.97 +- 0.05 GiB at the same settings, export parity, validation partition +3 items with neither stratum down more than 2.
- Costs (HF): G1 200 steps $2.51 (150: $2.14) + seed-0 eval with the validation partition $1.07 = **$3.58 ($3.21)**; incumbent validation baseline $0.49; G0 $2.51 + $1.07; seeds 1-2 $1.18 per arm; H3-Affine-4 seeds 1-2 $0.81; B200 and serving confirmation $1.12 Modal.

### Curated hard-domain SFT alternative (proposed, not authorized)
- Data: (1) OpenR1-Math verified DeepSeek-R1 worked solutions for the eligible olympiad and contest problems (Apache-2.0 dataset; R1 outputs MIT), filtered to at most about 6,000 tokens so rows fit 9,216; (2) NuminaMath human solutions only with an explicit, verified final answer; (3) Nemotron-Science solutions only where the independent gold screen agrees; (4) Pilot 1/2 student successes only after a human derivation audit; (5) matched retention replay. Smallest credible run: 150 steps, 1,200 rows with at least 600 eligible new rows, about $6.1 HF (data about $2.9, training $2.14, eval $1.07).
- Mandatory before training: the owner's sealed check on the exact rows; licence decisions (NuminaMath third-party rights, CC BY attribution, any teacher output); a human audit of 20 curated rows (automated review is blocked); G0 prespecified as above. If these cannot be met before Dec 9, keep H3-QAT-4.

### Other prepared items
- Forced thinking budget: `--reasoning-parser gemma4` is documented for Halo's Gemma-4 GRPO recipes and the patched image, but not verifiable here (vLLM not installed locally; the image's own check asserts no gemma4 reasoning parser) and our eval server passes none; a 16-prompt smoke ($0.40) is the gate before the $2.52 matched experiment.
- Verified Solver: the native sandbox path is now shown to work on Linux; tool-use smoke design and costs in `configs/edgethink/wave_g_solver_spec.json`.

### Verification
- `python -m pytest tests/edgethink/ -v -p no:cacheprovider | tee logs/latest.log`: **1815 passed, 3 skipped**.

## 2026-12-08 — Wave G-Curated: verified existing worked solutions plus retention replay, owner handoff

*Work on `work` at `2ea7765e`, uncommitted (not committed or pushed, as instructed). $0 GPU. Baseten Model APIs $0.3169 of a $0.35 hard cap, verification only. Nothing published; no training launched.*

### Files
- New: `scripts/edgethink/wave_g_curated.py`, `tests/edgethink/test_wave_g_curated.py`, `configs/edgethink/wave_g_curated.json`.
- Outputs (local only): `artifacts/wave_g_curated/` (`g1_training_rows.jsonl`, `g1_dataset/` with `rows.jsonl`, `heldout.jsonl`, `dataset/`, `manifest.json`; `manifest.json`; `audit_20.jsonl`; `components/`; `quarantine/math_human_solutions.jsonl`; `sources/` generations and their manifest; `work/`), `logs/wave_g_curated/` (`decontam_report.json`, `prepare_report.json`, `verify/`, `verify_batch2/`, `verify_grades.json`, build and fetch logs).

### Commands
- `python scripts/edgethink/wave_g_curated.py fetch-generations`: OpenR1-Math-220k `default` at `e4e141ec`, columns `uuid` and `generations` only, 100 row groups holding eligible rows, 1.384 GB compressed read, verified-complete generations of 5,581 rows kept (`openr1_r1_generations.jsonl.gz`, `1111c18b...66a0`).
- `python scripts/edgethink/wave_g_curated.py prepare`: candidates, deterministic checks, the pinned template and counter, decontamination, verification items.
- `python scripts/edgethink/wave_g_teacher.py --items artifacts/wave_g_curated/work/verify_items.jsonl --out-dir logs/wave_g_curated/verify --cap-usd 0.34 --max-tokens 3000 --launch`: 225 sent, 225 succeeded, 0 truncated, $0.2387.
- The same with `verify_items_batch2.jsonl`, `--out-dir logs/wave_g_curated/verify_batch2 --cap-usd 0.105`: 120 sent, 0 truncated, $0.0782. Total $0.3169. The key was never printed; no output contains it (searched).
- `python scripts/edgethink/wave_g_curated.py build`: exit 1 only for the protocol's data gate (below).

### Result
- **Final dataset: 1,200 rows = 150 steps x 8**; 544 new (math 218, chemistry 244, physics 82) + 656 replay. `dataset_sha256` **`a0e84d60c6359665348ce2a675f7b79a17aa1e30d540dfa146c2bc4a5f069b42`**; `g1_training_rows.jsonl` SHA-256 `e7aabe9a6e8581896ed319228fc55c64eda64a461ba6bb5a4d31975f918d5cac`. 1,204,975 supervised tokens (8,033 per step; Wave D 9,564).
- Realized supervised-token shares: math 0.424, chemistry 0.204, physics 0.053, replay 0.318 (targets 0.40 / 0.22 / 0.08 / 0.30). Every verified STEM row is used; the shortfall goes to math and replay 4:3 (`plan_shares`).
- Supervised tokens per row (min / median / p90 / max): math 729 / 2,322 / 3,166 / 3,487; chemistry 180 / 970 / 1,898 / 2,461; physics 278 / 602 / 1,784 / 2,278; replay 3 / 322.5 / 1,362 / 3,466. Rendered max 3,625 (cap 9,216).
- Math cells: olympiads R1-all 154, olympiads R1-split 32 (14.7%, capped at 15%), cn_contest 30, inequalities/number theory 2: the 3,500-token cap leaves few concise cn_contest traces (most R1 traces there run 4-8k tokens).
- **Data gate: 556 eligible verified new rows, under the protocol's 600: the build reports "G1 is not run".** Owner decision: accept, or verify more STEM (about 77 unsent chemistry MCQ, about $0.08), or run fewer steps.
- STEM verification: 345 independent solves (gold never sent) plus 5 Pilot 2 agreements; 324 agree, 21 disagree; 3 more rows dropped because their prose shared a 20-word window with a response (fail closed). MCQ letters: when v2 reads no letter, `solver_mcq_letter` reads a boxed letter prefix (refused if its value names another option) or a boxed value equal to exactly one option; without it 168 MCQ solves read as unanswered.

### Rejections (prepare)
- Math R1 (5,581 problems): over the 3,500-token cap 2,791, degenerate loop 586, conclusion not verified 98, contradictory boxed answers 44, no explicit conclusion 5, easy by Pilot 2 evidence 8; 2,049 valid, 1,880 after decontamination. Validation buckets 2,699, proof component 28.
- STEM: over the 2,500 cap 153, degenerate loop 132, contradictory 26, validation buckets 420, easy by Pilot 2 evidence 41, Pilot 2 gold disagreement 3, not reached in reasoning 2; 448 valid, 427 after decontamination.
- Human NuminaMath solutions (quarantined): 981 valid (3,642 without an explicit conclusion, 658 not verified), 795 after decontamination; not in the mix.

### Contamination (`logs/wave_g_curated/decontam_report.json`; 2,497 new candidates screened, 190 removed)
- AIME 2026 1, Omni-MATH 5, validation_160 v1 8, validation_160_v2 6, prior training data 29, Pilot 1 pool 2, Pilot 1 selected+reserve 4, internal duplicates 135. Zero matches against MATH-500, MATH test, AIME 1983-2025, AMC, MMLU-Pro test and validation, IFEval, BFCL, GPQA, SuperGPQA, TheoremQA, SciBench, WebInstruct test, the frozen 710, the 144 screen.
- Pilot 2 pool: 22 matches, intentional question reuse with the dataset's own worked solution, not removed. Replay: 6 of 3,193 rows matched BFCL and were removed; replay was not checked against prior training (it is prior training).
- Sealed: unresolved. The rows pass `wave_g_candidates.screen_rows` (1,200 clean, messages schema, unique ids).

### Eligibility (`configs/edgethink/wave_g_curated.json`)
- OpenR1/DeepSeek-R1 math: Apache-2.0 + MIT notices; **owner approval required** for NuminaMath-1.5 third-party rights in every math question.
- NuminaMath human solutions: **quarantined**, owner decision.
- Nemotron-Science-v1: CC BY 4.0, attribution and modification notice recorded per row.
- Competition terms (4.2 attribution, 6.1 non-infringement warranty, AGENTS.md public datasets and no eval overlap) read; pointer/hash release not relied on.

### Owner handoff
- Sealed check (PowerShell, repo root): `python scripts/edgethink/wave_g_sealed_check.py --candidates artifacts/wave_g_curated/g1_training_rows.jsonl --reference-dir reference --out logs/wave_g_curated/sealed_g1_training_rows.json` (rows carry no `text_sha256`; `raw_text` is matched as well).
- Human audit: `artifacts/wave_g_curated/audit_20.jsonl` (math 12, chemistry 6, physics 2; salted-hash order), not assessed by the agent.

### Verification
- `python -m pytest tests/edgethink/ -v -p no:cacheprovider | tee logs/latest.log`: **1870 passed, 3 skipped** (29 new tests in `test_wave_g_curated.py`).

## 2026-12-08 — Three-seed baseline confirmations and G1/G0 readiness for Wave G-Curated

*Commits `88b0bc31` (Google seeds-1-2 job), `bbf0360b` (Modal launcher, gate, G0 spec), `a2aa14a3` (baselines), `a8e60481` (curated dataset and arms) and the commit that carries this entry; the curated-data entry above is the dataset agent's own record. Adaptive expert iteration is retired as the source of G1 data (Phase 1B STOP accepted). No training launched; nothing published; `final_review` false.*

### Track 1: three-seed confirmations (HF $1.50 of $2.60)
- **H3-Affine-4 (pre-Wave-D, post hoc on the conv_w4_23 master), seeds 1 and 2:** job `6b1782f4d4e4160c76202273`, rtx-pro-6000, 1,088 s, $0.83, 33-minute limit ($1.51 worst). Re-packed from the master with the published moments (`f6b542bf...ce2a`): `model.safetensors` `4828e06b2b1c875f7ae53c74af78df5ab04a77b5f061f3d044cea166fdebb9da` (the recorded Wave C file), served decoder `1aa88e95...8adb`; 710 + 710 answered, 0 failed.
- **Google `gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa`, seeds 1 and 2:** job `6b178392d4e4160c762026aa` (new `google_qat_seeds12`, no probe, no bench), 879 s, $0.67, 23-minute limit ($1.05 worst); 710 + 710 answered, 0 failed.
- Scored with the frozen grader (`combined_deploy_21c3.py score-710`) and pooled with each arm's seed 0 (`scripts/edgethink/wave_g_baselines.py`, `logs/23f/three_seed_baselines.json`). H3-QAT-4's pooled numbers reproduce the recorded three-seed values exactly.

| three seeds | H3-QAT-4 | H3-Affine-4 | Google W4 QAT | stock BF16 |
|---|---|---|---|---|
| strict / relaxed math | 56.44 / 56.67 | 54.22 / 54.67 | 39.56 / 58.89 | 51.11 / 60.00 |
| MMLU-Pro | 64.58 | 60.56 | 65.42 | 69.31 |
| IFEval | 83.12 | 81.04 | 82.29 | 81.46 |
| BFCL | 88.75 | 88.12 | 81.04 | 80.83 |
| boxed-valid / truncated | 90.67 / 8.89 | 88.44 / 10.44 | 60.44 / 8.44 | 77.11 / 6.22 |
| strict / relaxed TPC | 6,513 / 6,488 | 6,859 / 6,798 | 9,855 / 6,612 | 6,767 / 5,749 |
| health (collapsed / stutters / dup. headers per seed) | 0 / 0 / 0 | 0 / 0 / 0 | 0.67 / 0 / 0 | 0 / 0 / 0 |
| strict-math SD across seeds | 0.38 | 4.73 | 1.68 | 5.09 |

Paired contrasts (points; 95% interval; problem-level bootstrap over seed-averaged items, 10,000 draws; Holm over 3 contrasts x 4 primary suites; others uncorrected):
- **H3-QAT-4 minus H3-Affine-4 (direct Wave D, now three seeds):** strict math +2.22 [-1.78, +6.22] (Holm 1.0); IFEval +2.08 [-1.67, +5.83]; **MMLU-Pro +4.03 [+0.83, +7.22], raw p 0.010, Holm p 0.092**; BFCL +0.62 [-0.42, +1.67]; relaxed math +2.00 [-1.78, +6.00]; truncation -1.56; relaxed TPC -271 [-898, +322]. Every point estimate favours the trained file; no contrast survives Holm. The seed-0 "MMLU-Pro +3.8" of Wave D is now +4.0 over three seeds with an interval above zero before correction.
- **H3-QAT-4 minus Google W4 QAT:** strict math **+16.89 [+11.11, +22.89] (Holm 0.002)**, BFCL **+7.71 [+4.38, +11.25] (Holm 0.002)**, IFEval +0.83, MMLU-Pro -0.83 [-4.44, +2.78]; relaxed math -2.22 [-6.67, +2.00]; boxed-valid +30.22; relaxed TPC -122 [-785, +577]. As at seed 0, the strict gap is answer-format adherence; relaxed math and MMLU-Pro are level.
- **Google W4 QAT minus stock BF16:** strict math -11.56 (Holm 0.002), MMLU-Pro -3.89 [-7.50, -0.42] (Holm 0.24), others level.
- Inference seeds of fixed checkpoints: these intervals do not cover training replication (one training run per lineage).

### Track 2: curated dataset (Baseten $0.3169 of $0.35; see the entry above)
- `artifacts/wave_g_curated/g1_training_rows.jsonl` (SHA-256 `e7aabe9a...5cac`, messages schema, 1,200 unique ids) and the Halo dataset `artifacts/wave_g_curated/g1_dataset/` (`dataset_sha256` `a0e84d60c6359665348ce2a675f7b79a17aa1e30d540dfa146c2bc4a5f069b42`): 544 new rows (OpenR1 DeepSeek-R1 math 218; Nemotron-Science GPT-OSS-120B chemistry 244, physics 82) and 656 replay rows; supervised tokens 1,204,975 (8,033 per step at 150 steps); shares math 0.424, chemistry 0.204, physics 0.053, replay 0.318 (targets 0.40 / 0.22 / 0.08 / 0.30; STEM short because verification is budget-bound).
- **G0, prespecified before any G1 result:** `match-g0` on the exact G1 rows: same 656 replay ids, 1,200 rows (identical updates), 544 new rows replaced by `shortest_natural_sft` rows (salted-hash order, stratum and 40 token bins); supervised tokens 1,227,175 (+1.84% of G1, within 2%); `dataset_sha256` `2e33611a2d39541e5663866ab70e5ce2a69e6f5e091afae078e029aecff6ea08` (`artifacts/wave_g_curated/g0_dataset/`). The matching tool's strata put the chemistry and physics rows with math, so G0's replacements for them are math continuation rows.
- **Owner handoff:** audit packet `artifacts/wave_g_curated/audit_20.jsonl` (math 12, chemistry 6, physics 2; salted-hash order; not assessed by any model here); sealed check (PowerShell, repo root): `python scripts/edgethink/wave_g_sealed_check.py --candidates artifacts/wave_g_curated/g1_training_rows.jsonl --reference-dir reference --out logs/wave_g_curated/sealed_g1_training_rows.json` (rows carry no `text_sha256`; `screen_rows` on the file: 1,200 clean, 0 missing text).

### G1 / G0 readiness (dry runs only)
- Arms `configs/edgethink/wave_g_g1_curated.yaml` and `wave_g_g0_curated.yaml` (the placeholder `wave_g_g1.yaml` / `wave_g_g0.yaml` are unchanged): Wave D's 38 Halo keys with learning_rate 2.0e-6, max_steps 150, warmup_steps 11, eval_steps 30, save_steps 75 (pause), max_length 9,216, `bf16_optimizer: true`, effective batch 8, weight decay 0, cosine, seed 42; start master `c109dac1...bc34`, grid check digest `1aa88e95...8adb`, start step-0 digest `441ddfb2...7dfe`, grid `3049efa3...84bc`; outputs `wave_g_23/g1_cur1`, `wave_g_23/g0_cur1`; held-out loss at 0, 30, 60, 75, 90, 120, 150; 40-minute limit, cap $4.00. BF16-frozen PLE in training against INT4 PLE in deployment, disclosed in the run record. One epoch, no repeated rows.
- `wave_g_train.py plan`: both arms launchable on HF h200 (expected 1,542 s, $3.33 worst). `wave_g_train_modal.py plan` for G1 on Modal H200: launchable (start master read from the Volume and checked against its `checksums.json`; refuses a G1 launch whose G0 is not locked), untested, needs a 5-step smoke.
- **Costs (expected; worst at the time limit):**

| item | Modal | HF |
|---|---|---|
| G1 smoke (5 steps) | $1.22 (required) | $0.95 (optional) |
| G1 training, 150 steps | about $2.4-2.6 (worst $3.98 at 42 min) | about $2.14 (worst $3.33) |
| master copy to the bucket / Volume | $0.25 | $0.25 |
| native export + seed-0 710 + bench (HF RTX) | $0.89 | $0.89 |
| validation v2: incumbent / G1 (HF RTX) | $0.49 / $0.18-0.49 | same |
| conditional G0 training + eval | about $2.5 + $1.07-1.38 | $2.14 + $1.07-1.38 |
| conditional seeds 1-2 per arm (HF RTX) | $1.18 | $1.18 |

  G1-first on HF: about $3.9-4.3 all-in (train $2.14, export and seed 0 $0.89, validation $0.67-0.98, copy $0.25). On Modal: about $4.9-5.3 with the required smoke, Modal share about $3.9-4.1 of the owner's $8.81. **Recommendation: HF** (cheaper, the path Wave D validated end to end, keeps G1 and G0 on one provider); Modal only if HF dollars must be kept for evaluation, after the smoke.
- **G1-first gate (seed 0, against H3-QAT-4 seed 0: strict 85, relaxed 86/150, IFEval 131, MMLU-Pro 150/240, BFCL 142, relaxed TPC 6,361):** positive on at least one of relaxed math >= 89/150, MMLU-Pro >= 155/240, or relaxed TPC <= 5,852 with relaxed >= 86 and strict >= 85; floors IFEval >= 127/160, BFCL >= 138/160, strict math >= 82/150, MMLU-Pro >= 144/240, **relaxed math >= 84/150 on every path (new; the incumbent's lowest seed)**, boxed-valid >= 130, truncated <= 18; validation v2 +3/160 over the incumbent with neither stratum down more than 2 (and >= G0 once G0 exists); generation health (710/710, 0 failed / collapsed / stutters / duplicate headers, loop rate <= 0.45); export integrity (verify-packed 258/258, served digest equal to the final fake-quant digest, file 5,914,469,108 B); footprint (vLLM load within +-0.05 GiB of 5.97 GiB at identical settings). If G1 fails, stop this intervention and keep H3-QAT-4.
- Deferred research recorded in the plan only: quantization-aware excess-loss data selection after RHO-LOSS (Mindermann et al., ICML 2022) and Rho-1 (Lin et al., 2024).

### Gates still open (owner)
1. Human audit of `artifacts/wave_g_curated/audit_20.jsonl` (>= 18/20 acceptable; rejected rows removed).
2. Sealed check on `g1_training_rows.jsonl` (command above).
3. Licence decisions: NuminaMath-1.5 problem statements behind every OpenR1 math row (third-party rights unresolved); Nemotron-Science CC BY 4.0 attribution and modification wording; the 795 NuminaMath human solutions stay quarantined.
4. The protocol's data gate: 556 eligible new rows against 600 (accept as a logged deviation, verify about 77 more chemistry items for about $0.08 beyond the $0.35 cap, or run fewer steps).
5. Approval to launch G1 (and the provider).

### Spend
| provider | cap | settled |
|---|---|---|
| HF Jobs | $2.60 | $1.50 ($0.83 + $0.67) |
| Baseten Model APIs | $0.35 | $0.3169 |
| Modal | $0 | $0 (billing shows nothing since Dec 7 20:00Z) |
| Baseten Sandboxes | $0 | $0 |
- Remaining by arithmetic: HF development about $14.57; Modal competition-funded about $8.81; Baseten Model API credits about $99.44. Bucket 68.52 GB (sum of the listing), under 80.0; private fallback repository 5.91 GB separately.

## 2026-12-08 — Wave G-Curated v2: sealed exclusions, audit flags and answer leakage removed; G0 re-matched

*One CPU-only repair pass; no paid work, no API request, no training. Files: `scripts/edgethink/wave_g_curated.py` (`build --exclude/--audit-salt/--version`), `configs/edgethink/wave_g_curated_v2_exclusions.json`, `tests/edgethink/test_wave_g_curated.py`.*

### Preserved (v1)
`artifacts/wave_g_curated/v1/` holds the v1 rows, Halo dataset, G0, manifest, components, audit packet, decontamination report and the owner's sealed output, with `SHA256SUMS` (rows `e7aabe9a...5cac`, audit `19db2fc8...d840`, sealed output `703ae791...330b`). The owner's audit findings stand as reported (15 acceptable, 1 borderline, 4 recommended exclusions; the 18/20 gate not cleared for v1).

### Owner's sealed check of v1 (`logs/wave_g_curated/sealed_g1_training_rows.json`)
1,200 decided, 1,194 kept, 6 excluded, all fuzzy 13-gram overlaps, all six OpenR1 math rows; 0 extraction, id or hash failures; 43,555 reference texts from 7 files (1 json, 3 jsonl, 3 parquet); 10 files ignored as unsupported formats. Applied as given; the reference questions were not examined.

### Exclusions (37 candidates, never selected in v2)
- Sealed check: 6.
- Owner audit flags: 5 — `53414038` (Nemotron RQA, inconsistent geometry and rotational-constant ordering), `88bd3e01` (Nemotron MCQ, wrong anisotropy formula kept in the target), `febad61c` (borderline optimality argument, verbose), `cdc560cc` (`## Result: 301` in the question), `85f88178` (missing injectivity argument). No existing valid alternative solution was substituted for them; their problems are simply out.
- **Answer leakage in questions: 26 OpenR1 math rows.** A scan of every candidate's user turn for Result / Answer / Ans / Solution headings and `\boxed{` (`logs/wave_g_curated/leak_scan_matches.json`) found 32 matches in 31 rows, each read: 23 state the answer in the question (including `cdc560cc`, excluded above as an audit flag; e.g. "Answer: 4000.", "## Result: 150", "ANSWER: 12"), 1 carries a full solution (`1d3debf1`), 2 hold empty "Result:" / "Solution:" headings and 1 a "Correct answer:" fragment (malformed upstream statements), and 4 are false positives kept: a story in which a character says "Answer: 100." (`3b4e4088`), a quoted lemma (`ba0100ef`), and two chemistry questions using the word "solution". The leak explains part of the R1 pass fraction of 1.0 the owner observed: these problems arrived with their answers.

### v2
- `artifacts/wave_g_curated/g1_training_rows.jsonl` **SHA-256 `e6e5e0b0d4321c14874cd82e7e58b66c5184cc248c0a6a5839168f6c248e1457`**; Halo dataset `artifacts/wave_g_curated/g1_dataset/` **`dataset_sha256` `5ed7ddebf1ec409d231eca3e666533b2ff13b411a51161733aad83dc0b70a313`**; 1,200 rows for 150 steps: 546 new (OpenR1 R1 math 222: olympiads R1-all 157, R1-split 32, cn_contest 31, inequalities/number theory 2; Nemotron chemistry 243: MCQ 161, RQA 82; physics MCQ 81) and 654 replay; 1,198,892 supervised tokens; realized supervised-token shares math 0.425, chemistry 0.204, physics 0.052, replay 0.319. Length caps unchanged (math <= 3,500, STEM <= 2,500; chemistry median 886).
- Checks: no excluded id present; the messages file and the Halo rows hold the same 1,200 ids with identical turns; the sealed-check text policy reads every row (1,200 clean, all `messages`); for every row the checker's extracted texts include exactly the first user turn (the 546 new rows also contribute their raw source text, which only widens matching); the checker's synthetic tests cover the messages schema (`test_messages_row_reads_first_user_turn` and the failure cases). Remaining heading match in v2: only the kept false positive `3b4e4088`.
- **Medium-hard math is exhausted at the cap.** The verified math pool is 1,845 rows (olympiads R1-all 1,777 before exclusions, R1-split 66, cn_contest 35, inequalities 2); cn_contest and inequalities are already ranked first and all fit-under-cap rows are used; the R1-split hard tail stays capped at 15%. No alternative exists without lifting the length cap or the tail cap; 10 of the 12 math rows in the fresh audit sample still have R1 pass fraction 1.0. The owner's concern about easy problems with repetitive long solutions is therefore not removed by this repair.
- Fresh audit packet (new salt `edgethink/wave_g_curated/audit/v2`, drawn once, no overlap with v1's 20): `artifacts/wave_g_curated/audit_20.jsonl` SHA-256 `10f33cef...9274` (math 12, chemistry 6, physics 2). Not assessed by any model here.

### Count reconciliations
- **544 / 556 (v1) and 546 / 556 (v2):** the data gate in `wave_g_train.build_g1` counts every row of the new-row component files; the math file holds the planned rows plus a 10-row margin and rows the token budget never reached (v1: 230 math + 244 chemistry + 82 physics = 556 counted, 544 used; v2: 232 + 243 + 81 = 556 counted, 546 used). Neither number is the eligible pool (1,845 verified math rows exist); the gate's 600 is not met by either figure, and the dataset size is fixed by the 150-step token plan.
- **324 / 326 (v1) and 322 / 324 (v2):** STEM rows in the mix = new independent agreements + 5 Pilot 2 agreements reused - 3 rows dropped for prose shared with an API response (v1: 324 + 5 - 3 = 326; v2: 322 + 5 - 3 = 324; v2 has two fewer agreements because the two flagged STEM rows are excluded before grading).

### G0
- `match-g0` on the v2 rows: same 654 replay ids, identical update count, supervised tokens 1,222,033 against G1's 1,198,892 (+1.93%, within 2%); `dataset_sha256` `05584691d9aa391dd1cb81eb5a6afec731dcd7336bfdc62613a86d3671a7d4da`. G0's new rows are `shortest_natural_sft` rows (prior training), none of the excluded candidates. Messages-format copy for its own sealed check: `artifacts/wave_g_curated/g0_training_rows.jsonl` `05a8875e...959e` (1,200 clean, unique ids).
- The curated arm YAMLs still pin the v1 dataset hashes; they must be updated to the v2 hashes above once the gates clear.

### Owner-only commands (PowerShell, repo root)
- G1 v2: `python scripts/edgethink/wave_g_sealed_check.py --candidates artifacts/wave_g_curated/g1_training_rows.jsonl --reference-dir reference --out logs/wave_g_curated/sealed_g1_training_rows_v2.json`
- G0 v2: `python scripts/edgethink/wave_g_sealed_check.py --candidates artifacts/wave_g_curated/g0_training_rows.jsonl --reference-dir reference --out logs/wave_g_curated/sealed_g0_training_rows_v2.json`
- Ignored reference files (prints names, extensions and sizes to the owner's terminal only; nothing leaves the machine): `Get-ChildItem reference -Recurse -File | Where-Object { $_.Extension -notin '.json','.jsonl','.parquet','.csv' } | Select-Object FullName, Extension, Length | Format-Table -AutoSize`. If any of them holds evaluation questions (for example `.txt`, `.tsv`, `.md`, `.arrow`, `.xlsx`), either convert it locally to `.jsonl` with a `question`/`problem` field inside `reference/` and re-run the checks, or report only its extension so checker support can be added; never send its content.

### Launch prerequisites still open
1. Owner sealed checks of G1 v2 and G0 v2 (exit 0, 0 extraction failures; any new overlap excluded).
2. Human audit of the fresh v2 packet: >= 18/20 acceptable (gate unchanged).
3. The data gate: 546 used / 556 counted against 600 — owner deviation decision.
4. Licences: NuminaMath-1.5 statements behind every OpenR1 math row; Nemotron-Science CC BY 4.0 attribution wording.
5. The ten ignored reference files confirmed to hold no required evaluation material.
6. Arm YAMLs set to the v2 hashes; G1 launch approval and provider.
If these are not met before the freeze, keep H3-QAT-4.

### Verification
- `python -m pytest tests/edgethink/test_wave_g_curated.py tests/edgethink/test_wave_g_train.py tests/edgethink/test_wave_g_candidates.py -q -p no:cacheprovider`: 95 passed.

## 2026-12-08 — Wave G-Curated final integrity reconciliation: G1 v3, G0 suspended, reference scope

*CPU only, $0. Files: `scripts/edgethink/wave_g_curated.py` (`finalize`), `configs/edgethink/wave_g_g1_curated.yaml`, `configs/edgethink/wave_g_g0_curated.yaml`, `configs/edgethink/wave_g_training_plan.json`, `tests/edgethink/test_wave_g_curated.py`. No job, API request or training.*

### Owner-operated results recorded
- **G1 v2** (`logs/wave_g_curated/sealed_g1_training_rows_v2.json`): 1,200 decided, 1,199 kept, 1 excluded (fuzzy 13-gram), 0 extraction / id / hash errors, 43,555 reference texts, all messages schema, text hashes absent; the owner verified the file's SHA-256 `e6e5e0b0...1457`, equal to the registered v2 hash.
- **G0 v2** (`logs/wave_g_curated/sealed_g0_training_rows_v2.json`): 1,200 decided, 722 kept, 478 excluded (fuzzy 13-gram 441, near-duplicate 11, structural 26; exact and normalized 0), 0 extraction errors.
- **The ten ignored reference files** (owner inventory): five 1-byte `.gitignore` files and five dataset-cache `.metadata` files (128 B x 4, 103 B x 1). Recorded as expected unsupported-format exclusions; no evaluation material.
- The owner accepted the 546-row deviation from the 600-row target, the caps (3,500 math, 2,500 STEM), the 15% olympiad tail and the remaining easy-math skew as documented limitations.

### Final G1 (v3)
- `python scripts/edgethink/wave_g_curated.py finalize --sealed logs/wave_g_curated/sealed_g1_training_rows_v2.json --version v3` (it re-derives the v2 `dataset_sha256` `5ed7ddeb...a313` from the v2 rows before changing anything).
- Removed: `wave_g_curated/openr1_math/0836b0b5-da89-5d8a-8d51-3441f02cd1a7` (new math row, 3,264 supervised tokens). **It is not in the fresh v2 audit packet**; the packet is unchanged.
- The protocol runs one epoch of exactly 8 x steps rows with steps a multiple of 10 in [150, 200]; rather than add any text the sealed check has not seen, the slot is filled by repeating one cleared replay row once (`instruction_following/personas_IF_3ayk37m848lpdbmdbsoqlvk4/off`, first in the salted replay order, as `...#repeat1`).
- **v3: 1,200 rows, 150 steps, 545 new, 654 replay + 1 repeat; 1,195,876 supervised tokens; shares math 0.4237, chemistry 0.2043, physics 0.0519, replay 0.3200.**
- `artifacts/wave_g_curated/g1_dataset_v3/` **`dataset_sha256` `1613dfab87e0e0d150a2c1815cd32243b89c3b42b22e259dae5c25cc0ca9dad5`**; messages file `artifacts/wave_g_curated/g1_training_rows_v3.jsonl` **`7a84f09a1a30d788a42db9ae0e1e463ae2469f65d998db46b607bb0a04964d15`**; id map `artifacts/wave_g_curated/id_text_map_v3.jsonl` `c07f57c8...de1c` (per row: id, kind, repeat_of, SHA-256 of the question text, of the raw source text and of the row) — the independent mapping that replaces the absent per-row text hashes; `manifest_v3.json`.
- Checks in `finalize` and after: the sealed decisions, the v2 messages file and the v2 Halo rows hold the same 1,200 ids; every v3 messages row equals its Halo row's turns; v3's only id outside v2 is the repeat; the checker's text policy reads all 1,200 v3 rows; v2 artifacts untouched.
- `configs/edgethink/wave_g_g1_curated.yaml` now pins v3; `wave_g_train.py plan` reports it launchable (HF h200, 150 steps, expected 1,542 s, worst $3.33). Schedule unchanged (warmup 11, pause and save at 75, eval every 30, held-out loss at 0/30/60/75/90/120/150).
- **Owner sealed check of the final dataset:** `python scripts/edgethink/wave_g_sealed_check.py --candidates artifacts/wave_g_curated/g1_training_rows_v3.jsonl --reference-dir reference --out logs/wave_g_curated/sealed_g1_training_rows_v3.json` (expected: 1,200 decided, 0 excluded, since every row's text was kept in the v2 check).

### G0 diagnosis (suspended; `wave_g_g0_curated.yaml` pin cleared so its plan refuses)
- **Replay vs continuation:** all 478 exclusions are continuation rows (478 of 546, 87.5%); **0 of the 654 replay rows** are excluded. The same 654 replay ids are kept in the G1 v2 check too: shared rows get identical decisions.
- **Extraction:** both files are the messages schema and the checker reads the first user turn of each; G1's new rows also carry `raw_text`, G0's rows do not (they add no text). No schema difference touches the replay rows; the difference in outcome lies in the continuation rows themselves.
- **Provenance (established from tracked records):** every continuation row is a `shortest_natural_sft` train row — ids `sft20a/train_math/...` (204) and `sft20a/train_math_v4/...` (342), source "student: pilot_b1 step 600 ... GRPO Round-1 rollouts, selection: shortest_natural" — whose problems are `train_math` prompts drawn from `agentica-org/DeepScaleR-Preview-Dataset@b6ae8c60` (`build_dataset_splits.py`, RUN_LOG 2026-12-02).
- **Reference scope (established from the repository's own split builder, without reading protected content):** `build_dataset_splits.py --data-dir reference/datasets` downloads into `reference/datasets/<name>/` the sealed sources MATH-500 (500) and AIME 2024/2025/2026 (30 each, parquet) **and** the candidate source DeepScaleR (`deepscaler.json`, 40,315 rows), and writes its own outputs `dev_math` (150) and `train_math` (2,500) to `reference/datasets/splits/`. The code names only MATH-500 and AIME as sealed (`SEALED_SOURCES`); DeepScaleR is `CANDIDATE_SOURCE`. The owner's checker aggregate matches this inventory exactly: json 40,315 (DeepScaleR), parquet 90 (AIME), jsonl 3,150 = 500 + 150 + 2,500. **The sealed checker therefore scans our own training-prompt corpus (the DeepScaleR candidate pool and `train_math` itself) as "reference", together with the sealed benchmarks and the frozen dev split.**
- **Evidence on the sealed benchmarks themselves:** `train_math` was built by deduplicating DeepScaleR against MATH-500 and AIME with the same procedure (exact, normalized, 13-gram) and an independent re-check removed nothing (RUN_LOG 2026-12-02, `manifests/dedup_report.json`).
- **Reading.** Established: the flagged rows are our training prompts; the reference directory holds that training corpus. Strong hypothesis, not yet established: the 478 overlaps are matches against `deepscaler.json` and `splits/train_math.jsonl` (permitted training-corpus self-overlap), not against MATH-500/AIME. Unresolved: whether any of them also matches the sealed files or the frozen `dev_math` split. Checker behaviour is consistent (same decisions on shared rows, synthetic tests pass).
- **Owner-only procedure to settle it (aggregate counts per folder only; nothing leaves the machine):**
  ```powershell
  foreach ($d in Get-ChildItem reference/datasets -Directory) { $o = Join-Path $env:TEMP "g0_scope_$($d.Name).json"; python scripts/edgethink/wave_g_sealed_check.py --candidates artifacts/wave_g_curated/g0_training_rows.jsonl --reference-dir $d.FullName --out $o; if ($LASTEXITCODE -eq 0) { $r = Get-Content $o -Raw | ConvertFrom-Json; "{0}: excluded_overlap={1} levels={2}" -f $d.Name, $r.aggregate.excluded_overlap, ($r.aggregate.overlap_by_level | ConvertTo-Json -Compress) } else { "{0}: checker exit $LASTEXITCODE (no readable texts in this folder)" -f $d.Name } }
  ```
  Report back only the per-folder counts. The same loop with `--candidates artifacts/wave_g_curated/g1_training_rows_v3.jsonl` shows where G1's seven historical exclusions came from, if wanted.
- **Historical exposure:** the `shortest_natural_sft` train split (4,612 rows) trained Arm B (`sft_21a`, 350 steps), the conventional W4 master `conv_w4_23` (Wave B, 350 steps = 2,800 rows) and H3-QAT (Wave D, 250 steps = 2,000 rows), i.e. the whole H3-QAT-4 lineage (stock -> conv_w4_23 -> H3-QAT), and the Prompt-23 CPDI arms. Dataset membership of the 478 rows is established; per-row exposure in each run is not (each run sampled a seeded subset of about 43-61% of the split; the sampler order was not replayed). If the per-folder check shows the overlaps are confined to `deepscaler/` and `splits/` (train_math), there is no evaluation-contamination finding: the lineage trained on its own documented training prompts. If any overlap falls in the MATH-500 or AIME folders, or in `dev_math`, the claims to qualify are every H3-QAT-4 / conv_w4_23 / Arm B result on that benchmark (sealed MATH-500 results, or the frozen dev-math numbers), and the corrective action is to remove those rows from any future training and re-evaluate on the unaffected items. No existing claim is withdrawn on the present evidence.

### Control decision and pre-G1 protocol amendment (`wave_g_training_plan.json` `protocol_amendment_g0`, fixed before any G1 result)
- G0 stays suspended. If the owner's per-folder check shows no G0 overlap with the sealed MATH-500 and AIME folders, G0 v2 may be re-cleared under that documented sealed scope by explicit owner decision and run as specified (matched replay, updates and supervised tokens within 1.93%), after a separate owner sealed check of the then-final G0 file. Otherwise G1 is screened against the immutable H3-QAT-4 incumbent only, the missing control is disclosed, and no claim that curated supervision beats ordinary continuation is made. Inference-seed comparisons are never described as training replications.

### Gates for G1
1. Owner sealed check of `g1_training_rows_v3.jsonl` (command above).
2. Owner review of the fresh v2 audit packet `artifacts/wave_g_curated/audit_20.jsonl` (>= 18/20 acceptable; unchanged by v3).
3. Licences: NuminaMath-1.5 problem statements behind all 222 OpenR1 math rows (OpenR1's Apache-2.0 card does not clear third-party rights in the statements); Nemotron-Science CC BY 4.0 attribution and modification notice wording for the 324 STEM rows (recorded per row); the 795 NuminaMath human solutions stay quarantined; no Baseten text in any target (checked).
4. The per-folder reference check above, to decide G0 and to close the historical question.
5. Incumbent baseline on validation v2 (about $0.49 HF) before the G1 screen is read; transfer rule: G1 >= incumbent + 3 of 160, neither stratum more than 2 below.
6. Explicit G1 authorization (HF h200, proposed hard cap $4.50).
Screening criteria unchanged: positive if relaxed math >= 89/150, or MMLU-Pro >= 155/240, or relaxed TPC <= 5,852 (with relaxed >= 86 and strict >= 85); floors relaxed >= 84, strict >= 82, MMLU-Pro >= 144, IFEval >= 127, BFCL >= 138; health, export integrity, footprint. If the audit fails or these gates cannot clear before the freeze, stop Wave G-Curated and keep H3-QAT-4.

### Verification
- `python -m pytest tests/edgethink/ -q -p no:cacheprovider`: 1873 passed, 3 skipped, 2 warnings in 524.91s (0:08:44).

---

## 2026-12-08 (Overnight CPU Handoff) — G1 v3 contamination gate binding, G0 v3 reconciliation, audit/eligibility prep, final eval & post-freeze harnesses

*CPU only, `$0` spent across all providers (HF, Modal, Baseten APIs, Baseten Sandboxes, personal). No training, GPU job, paid API call, `reference/` access, public fork push, HuggingFace publication, or `final_review=true` executed. Upstream `halo/competition` tip (`d1828363`) reviewed: competition cutoff moved to Dec 13, 11:59 PM PT (internal flagship freeze stays Wed Dec 9); `base_commit` stays pinned at `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`.*

### 1. G1 v3 Contamination Gate Binding & G0 v3 Restoration Prep
- **G1 v3 PASSED:** Bound owner-operated `logs/wave_g_curated/sealed_g1_training_rows_v3.json` (`2f24ca48eb9ffdae8bde2bdc705e133451bda04adf3e6e9fba64c089bbfd4ce6`: 1,200 candidates, 1,200 decided, 1,200 retained, 0 exclusions, 0 overlaps across all matching methods, 0 failures, 43,555 reference texts scanned) to registered v3 hashes (`g1_dataset_v3`: `1613dfab...`, Arrow == JSONL; `g1_training_rows_v3.jsonl`: `7a84f09a...`; `id_text_map_v3.jsonl`: `c07f57c8...`; 100% ID parity verified; `0836b0b5` absent; `#repeat1` cleared). Recorded locally in `logs/wave_g_curated/g1_v3_contamination_gate.json` and tracked in `configs/edgethink/wave_g_training_plan.json`.
- **G0 Reference-Scope Resolution & G0 v3 Reconciliation:** Recorded owner's per-folder G0 v2 checks (AIME 2024: 30/0, AIME 2025: 30/0, AIME 2026: 30/0, MATH-500: 500/0, isolated `dev_math.jsonl`: 150/0, DeepScaleR: 40,315/478 [441 fuzzy 13-gram, 11 near-dup, 26 structural, 0 exact/norm], combined splits: 2,650/177 -> attributable to `train_math`). Preserved all original v2 artifacts and reports (`g0_dataset` `05584691...`, `sealed_g0_training_rows_v2.json`), unchanged matching thresholds, and explicit qualification (not a complete historical training-lineage contamination audit).
- Built reconciled `G0 v3` locally via `wave_g_train.py match-g0` against `g1_dataset_v3/rows.jsonl`: `artifacts/wave_g_curated/g0_dataset_v3/` (`dataset_sha256: cbcb1fd54622301b86d9d11f42c5861c167c3abf778039cd7645a6ba1cbcdb9a`), `g0_training_rows_v3.jsonl` (`d9e9d40c...`), `g0_id_text_map_v3.jsonl` (`f617866f...`), 1,200 rows (655 identical replay incl. `#repeat1` + 545 continuation), 150 steps, 1,219,202 vs 1,195,876 supervised tokens (`+1.951%`, matched within 2% at 40 bins, 55 fallbacks). Because `G0 v3` differs from `G0 v2` by **13 new continuation rows** (532 shared, 14 dropped, 13 new) + `#repeat1`, `configs/edgethink/wave_g_g0_curated.yaml` stays disabled (`dataset_sha256: null`) pending owner-only scoped check (MATH-500, AIME 2024–2026, isolated `dev_math.jsonl`) and explicit clearance (`logs/wave_g_curated/g0_v3_reconciliation.json`).

### 2. Source Eligibility, Dataset Card & Fresh 20-Item Audit Prep
- Wrote `docs/WAVE_G_CURATED_SOURCE_ELIGIBILITY.md` (complete source-eligibility matrix, attribution/NOTICE block, transformation descriptions, Terms/FAQ/pointer-reconstruction analysis, quarantined 981 raw / 795 post-decontam NuminaMath-1.5 human solutions excluded, zero Baseten text in targets, explicit owner legal decision points) and unpublished draft `docs/WAVE_G_CURATED_DATASET_CARD.md`.
- Implemented `scripts/edgethink/wave_g_audit_sheet.py` + `tests/edgethink/test_wave_g_audit_sheet.py` reading unmodified `artifacts/wave_g_curated/audit_20.jsonl` (`10f33cef...`, all 20 IDs confirmed in v3) to generate `logs/wave_g_curated/audit_20_review_sheet.md` and `logs/wave_g_curated/audit_20_ai_prescreen.json` (`is_human_review: false`, `satisfies_human_audit_gate: false`). Independent AI pre-screen (non-human) flagged **2/20** borderline (`#9` chemistry RQA bare-box/prompt-quote/ambiguous proportionality; `#17` math untranslated Cyrillic `10 c` unit artifact), leaving `18/20` — right on the mandatory `>=18/20` human gate boundary.

### 3. Final G1 Preflight, `validation_160_v2` Wiring & All-In Cost Reconciliation
- Verified `configs/edgethink/wave_g_g1_curated.yaml`, Halo 1.3.0 `DistributedTrainerMixin._get_train_sampler()` deterministic single-GPU resume at step 75 (exact 1.000 epoch of 1,200 rows without replacement; `exposure_check` within `±0.5%`), storage guards (`76.32 < 80 GB` bucket, `82.23 < 95 GB` private), and dry-run plans (`wave_g_train.py plan` + `deploy`).
- Wired `scripts/edgethink/wave_g_val_eval.py` + `tests/edgethink/test_wave_g_val_eval.py` for standalone HF RTX PRO 6000 `validation_160_v2` evaluation (`incumbent` and `g1_cur1`, `14m` timeout, `$0.49` expected / `$0.64` worst / `$0.75` cap) and local `verify_answer_v2` transfer-gate scoring.
- Reconciled all-in costs in `docs/WAVE_G_G1_FINAL_PREFLIGHT.md`: Proposal 1 expected HF cost is **`$3.83`** (token-scaled) / **`$4.01`** (1.0x Wave D) — fits under the proposed `$4.50` HF cap with the `$0.49` incumbent baseline included — while worst-case timeout sum is **`$6.21` HF** (`$0.64 + $3.33 + $1.60 + $0.64`). Prepared separate copy-ready proposals for Proposal 1 (G1+screen), Proposal 2 (conditional seeds 1–2: `$0.81–$1.18` HF), and Proposal 3 (conditional G0 v3: `$3.36–$3.52` HF + `$0.25` Modal).

### 4. Final Evaluation Manifest, Research Evidence Matrix, Reproducibility Checklist & Post-Freeze Harnesses
- Wrote `configs/edgethink/final_evaluation_manifest.json` + `tests/edgethink/test_final_evaluation_manifest.py` (Outcome A: H3-QAT-4 flagship vs Outcome B: conditional G1 flagship; `AGENTS.md` `run.command` / `finetune.eval_command` templates), `docs/RESEARCH_EVIDENCE_MATRIX.md` (all 14 topics and 6 standing qualifications verified directly against raw `logs/23f/`, `logs/23e/`, `logs/23d/`, `logs/23c/`, `artifacts/memory_demo_23f/`, etc.), and `docs/REPRODUCIBILITY_CHECKLIST.md` (13-point inventory).
- Implemented and CPU-tested four post-freeze evaluation harnesses:
  1. `scripts/edgethink/verified_solver.py` + `configs/edgethink/verified_solver_eval.json` + `tests/edgethink/test_verified_solver.py` (allowlisted bounded tools `arithmetic`, `unit_conversion`, `solve_equation`, `matrix_ops`, `statistics`; strict input/timeout/I/O bounds; hidden gold isolation; local CPU + `BasetenBoundedToolExecutor` with explicit `network_isolated: false` disclosure; matched metrics calculator).
  2. `scripts/edgethink/predictive_compression.py` + `configs/edgethink/predictive_compression_spec.json` + `tests/edgethink/test_predictive_compression.py` (Track A raw-text NLL/bpt/bpb with BOS & non-overlapping sliding chunks, Track B conditional worked solutions with prompt+header masking, Track C two-part MDL break-even using verified serialized byte sizes, RHO-LOSS/Rho-1 documented as future work).
  3. `scripts/edgethink/reasoning_budget_eval.py` + `configs/edgethink/reasoning_budget_spec.json` + `tests/edgethink/test_reasoning_budget_eval.py` (`--reasoning-parser gemma4`, matched Condition A hard cutoff vs Condition B explicit `<channel|>` closure, malformed channel-transition audit, mandatory 16-prompt live smoke gate).
  4. `scripts/edgethink/constrained_memory_eval.py` + `configs/edgethink/constrained_memory_spec.json` + `tests/edgethink/test_constrained_memory_eval.py` (strict separation of disk bytes, load GiB, actual `nvidia-smi` peak MiB, KV capacity, concurrency, and OOMs; physical-GPU honesty guard verified against real `memory_demo_23f` `8,703 MiB` peak at 8 GiB target).
- Reconciled post-freeze campaign & CPDI budget (`docs/POST_FREEZE_CAMPAIGN_PLAN.md`, `configs/edgethink/post_freeze_campaign_plan.json`): Priorities 3–6 (`$9.55` HF + `$0.27` Baseten) fit cleanly under Outcome A (`$14.57` HF dev) and adapt cleanly under Outcome B; CPDI (`$13.05–$15.48` Protocol A, `$13.41–$19.61` Protocol B, `$22.44–$30.26` combined) formally deferred unless explicitly funded after Priorities 1–2.

### Verification
- `python scripts/edgethink/gate12_probe.py check-env`: **13 passed, 1 failed** (expected Windows host `whitehalo_1_3_0`), **0 warnings, 1 skipped** (`gpu`); all repo hygiene, size (`57.08 MB` tracked / `41.36 MB` added < `100 MB`, largest file `0.77 MB` < `10 MB`), protected-files, local-only-paths, no-obvious-secrets, and `final_review: false` checks passed.
- `python -m pytest tests/edgethink/ -v -p no:cacheprovider | Tee-Object -FilePath logs/latest.log`: **1895 passed, 4 skipped, 2 warnings in 503.34s (0:08:23)** (0 failures; +22 new CPU tests).

---

## 2026-12-08 (Wave G Final Cleanup & Pre-Launch Freeze) — G1 v4, G0 v4 sync, private packed-checkpoint persistence, and Stage A–E dry-run verification

*CPU only, `$0` spent. Paused before launching any paid HF job pending owner-operated sealed contamination clearance on `artifacts/wave_g_curated/g1_training_rows_v4.jsonl`. Previous `v3` sealed clearance (`2f24ca48...`) is preserved and NOT treated as automatic clearance of `v4`.*

### 1. Minimal G1 v4 Audit Cleanup (All Prior Versions & Audit Packet Preserved)
- Extended `scripts/edgethink/wave_g_curated.py::finalize` with optional `--source-version` and repeatable `--drop-id` so v4 derives cleanly from v3 without modifying `v2`, `v3`, `audit_20.jsonl` (`10f33cef...`), or any prior contamination reports.
- Dropped the two conservatively flagged audit rows (`09b77513`, `341206ea`) and filled the 2 slots with deterministic single repeats of two distinct previously cleared replay rows (`#repeat2`, `#repeat3`, beside v3's `#repeat1`; max replay multiplicity = `2`):
  - `artifacts/wave_g_curated/g1_dataset_v4/` (`dataset_sha256: 379954a4ad2b735338bbf782db94c15bb8b8b55f97c8deeb8fe52465619aa252`, Arrow == JSONL == manifest; `rows.jsonl` SHA-256 `eaf423ab...`).
  - `artifacts/wave_g_curated/g1_training_rows_v4.jsonl` (`df66969cf1d9319f57e6665c176f58531ebd84c84abd0f2da6e333937b21a5f6`), `artifacts/wave_g_curated/id_text_map_v4.jsonl` (`00256548c82dd730e68322ffccc8a0365d4eae598de341cd9ae11910a09c8a9f`).
  - Composition: `1,200` rows, `150` steps, `1,193,371` supervised tokens (`7,955.8` tok/step = `0.8319x` Wave D): math `220` (`505,143` tok, `42.33%`), chemistry `242` (`242,625` tok, `20.33%`), physics `81` (`62,081` tok, `5.20%`), replay `657` (`654` unique + `3` single repeats, `383,522` tok, `32.14%`).
  - Verified: `0` unseen texts outside v3, `0` Baseten prose leaks, `0` quarantined NuminaMath human solutions, `543/543` native Gemma-4 clean, `1,200/1,200` `screen_rows` clean, caps preserved (`<= 3500` math / `<= 2500` STEM / `<= 9216` rendered), exact messages == Halo row correspondence.
- Updated `configs/edgethink/wave_g_g1_curated.yaml`, `configs/edgethink/wave_g_training_plan.json` (`curated_v4`), `configs/edgethink/final_evaluation_manifest.json` (`contamination_gate_status: PENDING_OWNER_SEALED_CHECK_ON_V4`), and `docs/WAVE_G_G1_FINAL_PREFLIGHT.md`.

### 2. Prespecified G0 v4 Synchronization (Frozen Before G1 Results; Kept Disabled)
- Built `artifacts/wave_g_curated/g0_dataset_v4/` via `wave_g_train.py match-g0` against `g1_dataset_v4/rows.jsonl`: `dataset_sha256: 269352d4e46387a52642424ec277e9c78859cff5ac8439a6ea1ce0a91b5f3143` (Arrow == JSONL verified), `g0_training_rows_v4.jsonl` (`ed685ff5fc03734549237c6a065e4bf0cea984e2ce21955dfe145db4045f1023`, `1,200/1,200` `screen_rows` clean), `g0_id_text_map_v4.jsonl` (`b0702dabc4d4f019e98649851196c1e14011290ed398038041178cffdbc13887`), recorded in `logs/wave_g_curated/g0_v4_reconciliation.json`.
- Exact match: `1,200` rows, `150` steps, identical `657` replay rows/multiplicities (`383,522` tok), `543` math continuation rows (`833,244` tok), `1,216,766` supervised tokens (`+1.96% <= 2.00%` tolerance, `matched: true`, 40 bins, 60 fallbacks). Diff vs `G0 v2`: `528` shared, `18` dropped, `15` new continuation rows + `3` repeated cleared replay rows.
- `configs/edgethink/wave_g_g0_curated.yaml` points to `g0_dataset_v4` with `dataset_sha256: null` (verified refused by `wave_g_train.py plan`, `launchable: false`) pending separate owner scoped check and explicit authorization.

### 3. Live HF Storage Reconciliation, Safe Persistence Hook & Stage E Fix
- Read-only HF audit: `johannn05/edgethink-runs` bucket holds `68.523 GB` (`1,453` files); private HF repos hold `5.947 GB` (`johannn05/edgethink-h3-qat-4-fallback`); account-wide private storage = `74.470 GB` (`20.530 GB` under `95.0 GB` guard); `0` active HF jobs.
- Added optional `--persist-private-repo` to `scripts/edgethink/h3_affine_23.py` and `scripts/edgethink/wave_g_train.py deploy` plus `before_cleanup` join hook in `scripts/edgethink/deploy_bench_22f.py`: uploads the verified packed `h3_qat_ple_int4` checkpoint + `SHA256SUMS` to private repo `johannn05/edgethink-g1-cur1-packed` (`private=True` enforced before upload) AFTER `verify-packed` passes and joins before `model_dir` cleanup. Keeps bucket peak at `~76.43 GB` (`< 80.0 GB` operational stop) and account-wide peak at `~88.32 GB` (`< 95.0 GB` guard) while preserving both unique representations (continuous master + packed checkpoint).
- Fixed `scripts/edgethink/wave_g_val_eval.py` (`pack_from_train_dir`): replaced `memory_demo_23f.pack_target` (which hardcoded H3-QAT-4's SHA-256 digests and would have failed on Stage E for G1) with dynamic `train_report.json` `final_snap_sha256` + `5,914,469,108`-byte `verify-packed` verification while keeping strict H3-QAT-4 hash pins for `--arm incumbent`.

### 4. Verification
- All four dry-run plans passed (`submitted: false`): Stage A (`val160v2` incumbent, `14m`, `$0.49` exp / `$0.64` worst), Stage B (`g1_cur1` train on `g1_dataset_v4`, `launchable: true`, `problems: []`, `40m`, `$1.96–$2.14` exp / `$3.33` worst), Stage C/D (`g1_cur1` deploy with `--persist-private-repo johannn05/edgethink-g1-cur1-packed`, `staged_bytes: 0`, `35m`, `$0.89` exp / `$1.60` worst), Stage E (`val160v2` `g1_cur1`, `14m`, `$0.49` exp / `$0.64` worst). G0 v4 plan confirmed disabled (`launchable: false`).
- `python -m pytest tests/edgethink/test_wave_g_curated.py tests/edgethink/test_wave_g_train.py tests/edgethink/test_wave_g_val_eval.py tests/edgethink/test_final_evaluation_manifest.py tests/edgethink/test_h3_affine_23.py tests/edgethink/test_deploy_bench_22f.py -q -p no:cacheprovider`: **221 passed in 58.73s** (`0` failed).
- `python scripts/edgethink/gate12_probe.py check-env`: **13 passed, 1 failed** (expected Windows host `whitehalo_1_3_0`), **0 warnings, 1 skipped** (`gpu`).

---

## 2026-12-08 (Wave G — G1 v4 Authorized Execution & Behavioral Screen) — NOT QUALIFIED; Outcome A (`H3-QAT-4`) Confirmed Immutable Flagship

*Actual campaign expenditure: **`$2.7825` HF** of `$6.25` authorized cap (`$3.4675` unused; `$0.00` Modal, `$0.00` Baseten, `$0.00` personal; `0` active jobs). G0 remains disabled; no additional seeds, CPDI, publication, or `final_review=true` executed.*

### 1. G1 v4 Sealed Clearance Binding (`42a2273e`)
- Bound owner-operated `logs/wave_g_curated/sealed_g1_training_rows_v4.json` (`4ccd1b98ea289a5e3e323b914d8c227c4172fcdaeba86c7ed50f8e6eaa62665f`: `1,200` candidates, `1,200` decided, `1,200` retained, `0` exclusions, `0` overlaps across all 5 matching methods, `0` extraction/ID failures, `43,555` reference texts scanned) to `g1_training_rows_v4.jsonl` (`df66969cf1d9319f57e6665c176f58531ebd84c84abd0f2da6e333937b21a5f6`) and `g1_dataset_v4` (`379954a4ad2b735338bbf782db94c15bb8b8b55f97c8deeb8fe52465619aa252`) in `logs/wave_g_curated/g1_v4_contamination_gate.json`.

### 2. Stage A — Incumbent `H3-QAT-4` `validation_160_v2` Baseline (HF RTX PRO 6000)
- Job `6b18343b126924c4c850be07`: `433 s` (`7m 13s`), **`$0.3308` HF**. Exact H3-QAT-4 hashes verified (`441ddfb2...`, `83f8829e...`, `5,914,469,108` B, Humming+Marlin, `5.81 GiB` load), `160/160` completions (`0` failed, `475,100` tokens, `4,260.4 tok/s`).
- Local `verify_answer_v2` score: **`73/160` (`45.625%`)** — `math 24/80` (`30.00%`), `stem 49/80` (`61.25%`: chemistry `21/41`, physics `25/35`, engineering `3/4`), `30` truncated.

### 3. Stage B — `G1 v4` Hybrid QAT-SFT Training (HF H200)
- Job `6b1836646c8590431151bcbc`: `1,097 s` (`18m 17s`), **`$1.5236` HF**. Start digests (`c109dac1...`, `1aa88e95...`, `441ddfb2...`, `3049efa3...`) and dataset (`379954a4...`) verified; gradients on `258/258` wrapped layers (`84/84` fixed-affine) at steps 1–4, `0` non-finite grad norms (`max = 9.5625`), `84/84` affine buffers identical, `1,818/1,818` non-decoder tensors identical to stock; W3 mobility `0.1011%` (`2,226,376` codes across `84/84` layers), W4 mobility `0.4565%` codes / `9.5218%` scale groups across `174/174` layers; `600,927` in-run supervised tokens (`0.500` epoch).
- **Pre-registered step-75 pause gate triggered (`stopped_by_gate: true`, `final_step: 75`):** `held_out_loss` on Wave D's `shortest_natural_sft` test set rose monotonically (`0.3859 -> 0.4206 -> 0.4241 -> 0.4250`), halting Stage 2 while staging the verified step-75 master (`wave_g_23/g1_cur1/train/decoder_master.safetensors`, `7,780,467,752` B, SHA-256 `2b8021988f065a788e46db3c15b0c85b834da9c850aba138c431f9cd87d00d71`, `final_snap_sha256: 9533635febadf4dec5824f66a7a5de1d701c5c80eb1eb5463d6734a4cf0fb590`, `confirm_published: passed: true`).

### 4. Stage C/D — Native Export, Parity, Private Persistence, Frozen 710 Seed 0 & Serving Bench (HF RTX PRO 6000)
- Job `6b183b656c8590431151d222`: `1,215 s` (`20m 15s`), **`$0.9281` HF**.
- **Export & Parity (PASS):** `verify-packed` `258/258` exact (`84/84` calibrated affine buffers exact), `served_decoder_linear_sha256 == 9533635f... == final_snap_sha256`, `model.safetensors` `5,914,469,108` B (`3c62e958...`), `3.8785` decoder bpw, `5.97 GiB` resident weights (identical to `H3-QAT-4`), `HummingLinearKernel` (`gate_up`) + `MarlinLinearKernel` (`qkv/o/down`) + `CompressedTensorsEmbeddingWNA16Int` (`1.3535 GiB` PLE). Persisted with verified `SHA256SUMS` to private HF model repo `johannn05/edgethink-g1-cur1-packed` (`private: true`, `5.947 GB`, `17.4 s` background upload, `0` bucket bytes added).
- **Serving Bench (3 repeats, 0 failed):** `c=1` `216.0 ± 0.8 tok/s` (`4.55 ms/tok`, `16.8 ms` TTFT); `c=32` `2,792.6 ± 43.0 tok/s` (`7.16 ms/tok`, `3.03` / `2.92` GPU-s/correct strict/relaxed).
- **Frozen 710 Seed-0 Behavioral Screen (`queue-gate` 7/7 PASS, `710/710` answered, `0` fail/stutters/collapsed/duplicate-headers, loop `0.339`; `logs/wave_g_curated/g1_cur1_eval/seed0_vs_h3qat4.json`):**
  - `dev_math` strict: **`64/150` (`42.67%`)** vs `H3-QAT-4` `85/150` (`56.67%`) -> **`-14.00 pp`** (`95% CI [-22.67, -6.00]`) — **FAIL floor (`>= 82`)**
  - `dev_math` relaxed: **`65/150` (`43.33%`)** vs `86/150` (`57.33%`) -> **`-14.00 pp`** (`95% CI [-22.00, -6.00]`) — **FAIL floor (`>= 84`) & positive (`>= 89`)**
  - `dev_math` efficiency: mean tokens `3,382.2` vs `3,647.0`, `A@1024 = 8.0%`, `A@2048 = 24.0%`, `A@4096 = 36.0%` (`-9.3 pp`), `boxed_valid = 133/150` (PASS), `truncated = 7/150` (PASS), **`relaxed TPC = 7,805.2`** vs `6,361.1` (`+22.7%` worse) — **FAIL efficiency path (`<= 5,852`)**
  - `MMLU-Pro non-math`: **`140/240` (`58.33%`)** vs `150/240` (`62.50%`) -> **`-4.17 pp`** (`95% CI [-10.42, +2.08]`; STEM `53.57%` vs `62.50%` = **`-8.93 pp`**) — **FAIL floor (`>= 144`) & positive (`>= 155`)**
  - `IFEval`: `127/160` (`79.38%`) vs `131/160` (`81.88%`, `-2.50 pp`) — PASS on floor (`>= 127`)
  - `BFCL`: `142/160` (`88.75%`) vs `142/160` (`88.75%`, `0.00 pp`) — PASS (`>= 138`)

### 5. Stage E Decision, Storage Audit & Outcome
- **Stage E SKIPPED per explicit stop rule** (`G1 v4` definitively failed Stage D with `0/3` positive paths and `3` retention floor failures, plus `stopped_by_gate: true`), saving `$0.33–$0.64` HF.
- **Storage Audit:** Bucket `johannn05/edgethink-runs` = `76.411 GB` (`< 80.0 GB` operational stop, `3.589 GB` margin); private HF repos = `11.894 GB` (`edgethink-h3-qat-4-fallback` `5.947 GB` + `edgethink-g1-cur1-packed` `5.947 GB`, both `private=True` with `SHA256SUMS`); account-wide private total = `88.305 GB` (`< 95.0 GB` guard, `6.695 GB` margin).
- **Verdict:** **G1 v4 NOT QUALIFIED.** **Outcome A (`H3-QAT-4`) stands confirmed as the immutable flagship candidate** for the Wednesday Dec 9 internal freeze. G0 remains disabled (and because G0 was not run, no curated-vs-continuation claim is made).



---

## 2026-12-08 (Tuesday P0 Execution Campaign — P0.1 Real Baseten Pilot, P0.2 Six-Model Compression, P0.3 Constrained Memory, P0.4 Storage/G0-75/Audits)

*Actual campaign expenditure: **`$1.6026` HF** of `$3.60` authorized cap (`44.5%`; `$1.9974` unused), **`~$0.0105` Baseten** conservative 8-GiB/vCPU upper bound of `$2.00` cap (`0.5%`), **`~$0.02` Modal** (`69.6 s` CPU container, pending billing-report settle) of `$0.25` cap, `$0.00` personal. All protected reserves (`$20` HF / `$30` Modal), final-validation funds (`$16` HF / `$9` Modal), and `$30` personal funds untouched. Zero training, zero G0 launch, zero public publication, `final_review: false`, `0` active HF jobs, `0` active Modal containers.*

### 1. P0.1 — Real Baseten Verified Solver Pilot (20 Disjoint Tasks, 4 Matched Conditions)
- Fixed `_BASETEN_FIXED_RUNNER` in `scripts/edgethink/verified_solver.py` (replaced arithmetic-only stub with trusted pure-stdlib 5-tool JSON-dispatch runner; reused one persistent `BasetenSession` per arm; fixed Gemma-4 string-protected key quoting) and built `scripts/edgethink/run_verified_solver_pilot.py` + `extract_gradable_final_turn` multi-turn grader.
- Job `6b1877796c8590431152a1d6` (`rtx-pro-6000`, `769 s`, **`$0.5874` HF** <= `$1.25` cap) + real native Linux `BasetenSandbox` (`3` microVM sessions closed cleanly in `finally:`, `161.79 s` wall total, **`$0.0105`** 8-GiB/vCPU upper bound <= `$2.00` cap; `network_isolated: false` disclosed; live canary passed on `arithmetic`, `unit_conversion`, `matrix_ops`, and `disallowed_operation` refusal).
- **Results (`logs/verified_solver/p01_pilot20_summary.json`, `docs/P01_VERIFIED_SOLVER_PILOT_REPORT.md`):**
  - `H3-QAT-4` no tools -> with Baseten tools: **`8/20` (`40.0%`) -> `10/20` (`50.0%`, `+10.0 pp`)**; tokens/correct `6,304.8 -> 4,822.4` (`-23.5%`); wall GPU-s/correct `11.32 -> 8.07 s` (`-28.7%`); provider cost/correct `$0.00865 -> $0.00664` (`-23.2%`, matching Google W4 QAT no-tools `$0.00666` at half the model size); `10/10` valid/ok/used (`100%`); `+3` rescues (`1` directly tool-driven, `2` zero-call trajectory variance) / `-1` regression (sign flip in final prose after exact `-46.136` tool result).
  - `Google Official W4 QAT` (`google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa`) no tools -> with Baseten tools: **`12/20` (`60.0%`) -> `12/20` (`60.0%`, `0.0 pp`)**; wall GPU-s/correct `8.71 -> 7.72 s` (`-11.4%`); provider cost/correct `$0.00666 -> $0.00637` (`-4.4%`); `15/15` valid (`100%`), `12/15` ok (`80%`, `3` multi-line Python `validation_error`s on one task), `11/12` used (`91.7%`); `+2` genuine tool-driven rescues / `-2` regressions (`1` radian/degree `cos(150)` argument error, `1` zero-call budget timeout).
  - **Diagnosis & Recommendation:** Zero-cost scaffolding defects (`cos` radian docs, single-expression constraint in `arithmetic`, duplicate-call dedup, MCQ letter boxing) account for all tool execution failures while native tool validity is already `100%`; genuine trainable weaknesses are `0/25` use of non-`arithmetic` tools and late invocation (`763–1,132` pre-tool tokens). Recommend **no narrow sandbox-grounded training tomorrow** prior to fixing scaffolding and running the costed 6-condition `eval_80` expansion (`~$1.45` est. HF + `$0.05` Baseten).

### 2. P0.2 — Six-Model Predictive Compression & Two-Part MDL (`vllm-0.32.0-1.3.0`)
- Built frozen Track 1 (`artifacts/predictive_compression/track1_raw_prose.jsonl`, `1b1e3865...`, `119` held-out docs: Dec 2026 arXiv science/CS + IETF RFCs + CC-BY-SA Wikipedia, `69,505` tokens, `318,788` bytes) and Track 2 (`track2_worked_solutions.jsonl`, `ca3a9f1c...`, `137` held-out `shortest_natural_sft` test rows, `190,625` supervised tokens) + `scripts/edgethink/run_predictive_compression.py`.
- Canary calibration runs `6b18760a6c85904311529eff` (`195 s`, `$0.1490`) & `6b18777e6c8590431152a1db` (`118 s`, `$0.0901`) + full 6-model completion run `6b1878ce6c8590431152a3b4` (`694 s`, `$0.5301`) = **`$0.7692` total P0.2 HF** (<= `$1.75` cap).
- **Likelihood-Alignment Canary (`stock_bf16`):** PASS (`prompt_logprobs=1` vs `5` max diff `0.000000`, `10/14` prefix next-token matches, `max_abs_diff = 0.05678`, `13/14` non-top1 observed tokens present, coherent `4.0394` vs shuffled `8.4572` nats).
- **Track 1 Raw Prose (`bpb` / `bpt`, `logs/predictive_compression/p02_six_model_summary.json`, `docs/P02_PREDICTIVE_COMPRESSION_REPORT.md`):**
  - `Google W4 QAT` (`11.514 GB`): **`0.9621 bpb`** / `4.4128 bpt` (`-0.1572` vs Stock BF16, `95% CI [-0.1666, -0.1471]`)
  - `G1 v4 step 75` (`5.914 GB`): **`1.0983 bpb`** / `5.0372 bpt` (`-0.0210` `[-0.0258, -0.0165]`)
  - `Stock BF16` (`15.993 GB`): `1.1193 bpb` / `5.1336 bpt` (ref)
  - `H3-Affine-4` (`5.914 GB`): `1.1234 bpb` / `5.1523 bpt` (`+0.0041` `[-0.0020, +0.0106]`)
  - `Trained W4-4` (`6.095 GB`): `1.1453 bpb` / `5.2532 bpt` (`+0.0261` `[+0.0212, +0.0311]`)
  - `H3-QAT-4` (`5.914 GB`): `1.2304 bpb` / `5.6434 bpt` (`+0.1112` `[+0.1054, +0.1172]`)
- **Track 2 Conditional Worked Solutions (`137` rows, `190,625` sup tok, identical `5.914 GB` format):**
  - `H3-QAT-4` **`0.4641 bpt`** (`math 0.3115`) strictly beats `H3-Affine-4` `0.4776 bpt` (`math 0.3256`; `Δ = -0.0135 bpt` `[-0.0149, -0.0120]`) AND `G1 v4` `0.5378 bpt` (`math 0.4062`; `Δ = +0.0737 bpt` `[+0.0659, +0.0803]` driven almost entirely by math `+0.0947 bpt`, directly matching G1's `-14.00 pp` `dev_math` drop while revealing an alignment-tax double dissociation against Track 1 raw prose).
- **Track 3 Two-Part MDL Frontier (`L_total = 8S + D*r`, coding cost only):** Undominated frontier on Track 1 is `G1 v4` (`D < 306.44 GiB`) and `Google W4 QAT` (`D > 306.44 GiB`); `Stock BF16`, `W4-4`, `H3-Affine-4`, and `H3-QAT-4` are dominated on raw-prose MDL (though `H3-QAT-4` still beats `Google W4 QAT` below `155.49 GiB` and `Stock BF16` below `675.51 GiB`).

### 3. P0.3 — Matched Constrained-Memory Serving (`Google Official W4 QAT` vs `H3-QAT-4`)
- Job `6b18739e126924c4c851981b` (`rtx-pro-6000`, `322 s`, **`$0.2460` HF** <= `$0.60` cap; `logs/23f/p03_constrained_memory_comparison.json`).
- **Allocation-constrained 96 GB RTX PRO 6000 proxy (NOT physical 8/12 GB consumer GPUs):**
  - **12 GiB tier (`util=0.1255, ctx=16k`):** `Google Official W4 QAT` (`11.08 GiB` weights, `13,641 MiB` load peak, `MarlinLinearKernel`) -> **`OOM_STARTUP`** (`ValueError: No available memory for the cache blocks`, `0` KV cache, `0/32` served) vs `H3-QAT-4` (`5.73 GiB` weights, `5.08 GiB` KV cache / `142,621` tok / `8.7×` conc, `5,335.8 tok/s` c=32, `12,777 MiB` transient load peak).
  - **8 GiB tier (`util=0.0837, ctx=4k`):** `Google Official W4 QAT` -> **`OOM_STARTUP`** (`11.08 GiB` weights, `13,641 MiB` peak) vs `H3-QAT-4` (`5.73 GiB` weights, `1.10 GiB` KV cache / `20,493` tok / `5.0×` conc, `4,075.2 tok/s` c=32, `8,703 MiB` transient load peak).

### 4. P0.4 — Storage Migration, Matched 75-Step G0 Prep, and CPU Audits
- **P0.4A (G1 Master Migration):** Copied `wave_g_23/g1_cur1/train/decoder_master.safetensors` (`7,780,467,752` B) to Modal Volume `edgethink-runs:/masters/wave_g_g1_cur1/decoder_master.safetensors` (`ap-L7kk8eQdjl834MKegNB5Kz`, `69.6 s`), verified full destination SHA-256 **`2b8021988f065a788e46db3c15b0c85b834da9c850aba138c431f9cd87d00d71`** + independent readback, and deleted ONLY the redundant HF bucket master. Live HF bucket `johannn05/edgethink-runs` dropped to **`68.771 GB`** (`68,770,624,806` B, `1,551` files; private repos `11.894 GB`; account total **`80.665 GB`** << `95.0 GB` guard).
- **P0.4B (Matched 75-Step Exploratory G0 Prep):** Documented in `docs/WAVE_G_G0_75STEP_PROTOCOL.md`. Exact Halo `seed=42` `randperm(1200)[:600]` matched G1's actual step-75 in-run exposure to the exact token (`600,927`, `0.000%` error); on frozen unmodified `G0 v4` (`269352d4...`), the exact first-half draw is `626,976` supervised tokens (`+4.335%` residual: non-replay `424,055` vs `420,715` [`+0.794%`], replay `+15` rows / `+22,709` tok). Exact 5-part owner-only scoped contamination-check commands recorded; `wave_g_g0_curated.yaml` remains disabled (`dataset_sha256: null`).
- **P0.4C (CPU Reproduction & Forced-Budget Audit):** Documented in `docs/P0_REPRO_AND_BUDGET_AUDIT.md`. `gate12_probe.py check-env` 13/13 repo checks PASS (`44.97 MB` added incl. history < `100 MB`; `0` secrets; `0` protected paths touched); upstream `halo/competition` cutoff updated to Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC); surfaced critical pre-submission blocker that `scripts/edgethink/reproduce_eval.py` must be created and fresh-clone tested before Dec 9–13 submission freeze.


---

## Tuesday Evening Wave 1: Pre-Freeze Research Campaign (2026-12-08)

*Actual Wave 1 expenditure: **`$1.6171` HF** of `$3.25` authorized aggregate cap (`49.8%`; `$1.6329` unused), **`$0.0254` Baseten** conservative 8-GiB/vCPU ceiling of `$0.25` cap (`10.2%`; actual 1-GiB `~$0.0098`), **`$0.00` Modal**, **`$0.00` personal**. Reconciled remaining HF dev balance: **`~$8.56`**; Modal dev **`~$8.79`**; Baseten **`~$99.40`**. All protected reserves (`$20` HF / `$30` Modal), final-validation reserves (`$16` HF / `$9` Modal), and `$30` personal funds untouched. Zero training, zero G0 launch, zero sealed-eval access, zero public publication, `final_review: false`, `0` active HF jobs, `0` active Modal containers. Live HF bucket: `68.861 GB` (`68,860,573,294` B, `1,579` files); total HF private account: `80.755 GB` (`< 95.0 GB`).*

### 1. Workstream 1 — Reproduction Harness, Live Smoke, `--stop-at-pause`, and Submission Readiness
- Implemented standalone `scripts/edgethink/reproduce_eval.py` (supports external `VLLM_SERVER_URL` & local `vllm serve`, `--report_to=none`, strict `/tmp/...` output isolation, zero extra pip packages, SymPy + `wave_g_verify` local grading) + `tests/edgethink/test_reproduce_eval.py` (5/5 CPU tests).
- Live end-to-end smoke `6b1898986c8590431152d87f` (`rtx-pro-6000`, `5m 51s`, **`$0.2681` HF** <= `$0.60` cap): **PASSED** on private `johannn05/edgethink-h3-qat-4-fallback` and 8 non-sealed `dev_math` items across Mode A (`local_vllm_serve`, `8/8` gradable, `3/8` strict at `max_tokens=2048`, `/tmp/edgethink_smoke_local`) AND Mode B (`external_vllm_server_url`, `4/4` gradable, `2/4` strict, `0.0s` startup, `/tmp/edgethink_smoke_external`), with `repo_tree_untouched: true`. Clearly distinguished from post-freeze credential-free clean-checkout reproduction (`docs/WAVE1_SUBMISSION_READINESS.md`).
- Populated pre-freeze fields in `competition/submission.yaml` and `competition/SUBMISSION.md` (`final_review: false`, schema parity verified against `halo/competition`); audited dataset redistribution eligibility, `trufflehog` trajectory protocol, and itemized final-validation reserve cost (`$7.78` expected / `$13.30` hard cap vs `$16` HF; `$1.65` expected / `$4.00` cap vs `$9` Modal).
- Implemented and CPU-tested `--stop-at-pause` in `scripts/edgethink/wave_g_train.py` (keeps `smoke=False`, runs full step-0 and step-75 screens, caps timeout to `30m` = `$2.50`, skips stage 2) while keeping `wave_g_g0_curated.yaml` strictly disabled (`dataset_sha256: null`), and appended Section 7 stage-by-stage storage-headroom note (Modal archival BEFORE optional packed persistence, keeping peak HF private storage `<= 88.55 GB`) to `docs/WAVE_G_G0_75STEP_PROTOCOL.md` without rewriting existing owner commands.

### 2. Workstream 2 — Six-Condition Verified Solver `eval_80` (`6b1891ae126924c4c851c54f`)
- Applied all 5 scaffolding v2 fixes (`sind`/`cosd`/`tand`/`radians`/`degrees` + radian docs, single-expression arithmetic docs, duplicate-call deduplication, shared MCQ letter-boxing across `no_tools`/`with_tools`, clean final-turn grading), froze `configs/edgethink/eval80_verified_solver_spec.json`, and ran all 6 conditions (`480/480` tasks, `0` errors) in `24m 32s` (**`$1.1244` HF** <= `$2.10` cap + **`$0.0254` Baseten** 8-GiB/vCPU ceiling <= `$0.25` cap; `logs/verified_solver/w1_eval80_summary.json`, `docs/WAVE1_EVAL80_SOLVER_REPORT.md`):
  - `H3-QAT-4`: `36/80` (`45.00%`) -> `38/80` (`47.50%`, `+2.50 pp` `[-6.25, +11.25]`); **direct vs zero-call split**: `1` direct tool rescue vs `1` tool regression (**net direct tool = `0`**), `7` zero-call rescues vs `5` zero-call regressions; **`100.0%` schema validity (`34/34`)**, **`97.1%` exec success (`33/34`)**, `90.9%` result use, `0` duplicates, `0` rad/deg bugs, lowest GPU-s/correct (`2.77s`) and cost/correct (`$0.00229`).
  - `Google Official W4 QAT`: `31/80` (`38.75%`) -> `24/80` (`30.00%`, `-8.75 pp` `[-18.75, +1.25]`); **net direct tool = `-6`** (`1` rescue vs `7` regressions); collapsed to **`48.9%` schema validity (`23/47`)** due to `24` dropped `<|"|>` delimiter `schema_error`s.
  - `Stock BF16`: `43/80` (`53.75%`) -> `41/80` (`51.25%`, `-2.50 pp` `[-11.25, +6.25]`); **net direct tool = `-2`** (`3` rescues vs `5` regressions); `94.3%` validity (`50/53`), `3` duplicates caught cleanly.
  - **Headline Cross-Model Signal:** Under real Baseten tool use (`with_tools`), `H3-QAT-4` significantly outperforms `Google Official W4 QAT` by **`+17.50 pp` (`[+6.25, +28.75]`, `+14/80`)** and closes within **`-3.75 pp` (`[-15.0, +6.25]`)** of `Stock BF16` at `2.7x` smaller serialized size and `1.54x` lower cost/correct! No pre-freeze sandbox-grounded training recommended; residual gap is selective tool routing & multi-tool diversity (`H3-QAT-4` called `arithmetic` 34/34 times).

### 3. Workstream 3 — Forced Reasoning-Budget 16-Prompt Live Smoke (`6b1892f06c8590431152ce98`)
- `rtx-pro-6000`, `4m 54s` (**`$0.2246` HF** <= `$0.55` cap; `logs/reasoning_budget/w1_rb_smoke_summary.json`, `docs/WAVE1_REASONING_BUDGET_SMOKE_REPORT.md`).
- **Genuine Runtime Enforcement VERIFIED on BOTH `/v1/completions` AND `/v1/chat/completions`:** `16/16` exact prompt token-ID parity; Condition B (`max_tokens=1024, thinking_token_budget=768`) enforced `max_thought=766` (`16/16 <= 768` vs `15/16` at `1021` in Condition A), closed `16/16` (`100%`) channels cleanly (`0` leaked tags), preserved exact `254`-token answer reserve on all `15` forced prompts, and respected `<= 1024` total tokens (`16/16`).
- **Critical Diagnostic Negative Finding:** Despite clean forced `<channel|>` closure, **`15/16` (`93.75%`) STILL truncated inside the 254-token answer channel without `\boxed{}`** because Gemma-4 E4B immediately started rewriting a step-by-step derivation from Step 1; strict accuracy remained `1/16` (`6.25%`) across all 3 regimes (Retrospective `A@1024`, Live Cutoff A, Live Closure B). Revised Wave 2 sweep plan gated behind a mandatory `$0.64` Stage-0 `reserve=512` (`B=2048/4096`) gate before committing `$2.75–$3.48` verified hard cap for 4 models.

### 4. Additional CPU Audits (`$0.00`)
- **Predictive Compression Audit (`docs/WAVE1_COMPRESSION_AUDIT.md`):** Explained `10/14` prefix matches as rank `> 20` on the exact 4 high-entropy / topic-switch tokens (`pos 1, 2, 9, 10`), documented eager (`0.05678`) vs compiled (`0.01696`) BF16 tolerance, flagged missing packed-model canary on `H3-QAT-4`/`Google W4 QAT`, computed exact Track 2 token-weighted decomposition showing **`math` (`77.47%` of tokens) drives `99.56%` (`+0.07336` of `+0.07368` bpt) of G1's Track 2 regression**, and proposed a `$0.32` expected (`$0.55` cap) style-controlled math likelihood follow-up (equations/answers only, zero jobs launched).
- **Constrained-Memory Follow-Up (`docs/WAVE1_CONSTRAINED_MEMORY_FOLLOWUP.md`):** Extracted vLLM 0.32.0's own exact byte accounting (`budget_{8,12}gib.log` line 88: `6.21 GiB` weights+ctx, `0.64 GiB` activation peak at `4096`, `0.07–0.13 GiB` CUDA graphs, `0.22 GiB` KV overshoot + allocator slack), identifying supported flags (`--kv-cache-memory`, `max_num_batched_tokens=1024`, `max_num_seqs=8/16`, `cudagraph_capture_sizes=[1,2,4,8]` / `enforce_eager=True`, `expandable_segments:True`) and proposing a `$0.25` expected (`$0.46` cap) strict-peak follow-up while preserving the allocator-proxy disclosure (never claiming physical 8 GB consumer GPU fit).


---

## Wave 2 Pre-Freeze Campaign & Offline EAC Feasibility Audit (2026-12-09)

*Actual Wave 2 expenditure: **`$0.7517` HF** (`$0.2979` Item B + `$0.4538` Item D) of `$6.58` authorized HF cap (`11.4%`; `$5.8283` unused), **`$0.00` Modal** (of `$0.25` cap; G0 not run), **`$0.00` Baseten**, **`$0.00` personal**. Reconciled remaining dev balances: HF **`~$7.81`**, Modal **`~$8.79`**, Baseten **`~$99.40`**. All protected reserves (`$20` HF / `$30` Modal), final-validation reserves (`$16` HF / `$9` Modal), and `$30` personal funds untouched. Zero training, zero G0 launch, zero Item C GPU launch, zero sealed-eval access, zero public publishing, `final_review: false`, `0` active HF jobs, `0` active Modal containers. Live HF bucket: `68.918 GB` (`68,917,926,967` B, `1,595` files); private repos `11.894 GB`; total HF private account: `80.812 GB` (`< 95.0 GB`).*

### 1. Wave 2 GPU Workstreams (`docs/WAVE2_RESULTS_REPORT.md`)
- **Item A — G0 Matched 75-Step Continuation:** **KEPT DISABLED (`$0.00` spent).** Wave 2 prompt carried the unfilled placeholder `[INSERT ACTUAL FIVE-PART CHECK RESULTS AND EXPLICIT G0 AUTHORIZATION HERE.]`; per explicit rule, `configs/edgethink/wave_g_g0_curated.yaml` retains `dataset_sha256: null`, zero G0 jobs launched, and exact 5-part owner-only contamination-check commands are preserved in `docs/WAVE_G_G0_75STEP_PROTOCOL.md`.
- **Item B — Forced Reasoning-Budget Stage 0 (`6b18cb676c8590431153231d`, `rtx-pro-6000`, `6m 30s`, `$0.2979` HF <= `$0.64` cap):** **COMPLETED — STAGE 1 GATE FAILED ON ALL 3 PAIRS (`logs/reasoning_budget/w2_rb_stage0_summary.json`).** All `6/6` conditions completed (`50` `dev_math` prompts each, `06d2c560...`):
  - `B=1024` concise (`T=768/R=256`): cutoff `5/50` (`10%`) vs closure `6/50` (`12%`, `+1/50`, `84%` truncated) -> FAIL.
  - `B=2048` (`T=1536/R=512`): cutoff `11/50` (`22%`) vs closure `12/50` (`24%`, `+1/50`, `100%` channel closed yet **`64%` STILL truncated in 512-tok answer tail**) -> FAIL.
  - `B=4096` (`T=3584/R=512`): cutoff `24/50` (`48%`) vs closure `21/50` (`42%`, **`-3/50` [`-6.0 pp`], 1 rescue vs 4 regressions**, `24%` trunc) -> FAIL.
  - Mechanism: native vLLM `thinking_token_budget` reliably closes `<channel|>`, but Gemma 4 E4B spills unfinished derivations into the visible answer channel rather than summarizing a boxed answer. Stage 1 retired (saves `~$2.52` HF).
- **Item C — Style-Controlled Predictive Likelihood:** **PREPARED & HELD PENDING G0 (`$0.00` GPU spent).** Built frozen 60-problem independent math corpus (`artifacts/predictive_compression/style_controlled_math_60.jsonl`, SHA-256 `b0619e5a...`, `20` paired style-B solutions, `0` 13-gram overlap with `dev_math`), strict `full_solution` / `equation_tokens` / `final_answer_tokens` masks, per-model packed likelihood canaries, and `17m` (`$0.7792 <= $0.78`) runner (`scripts/edgethink/run_style_controlled_likelihood.py`, `4/4` CPU tests). Held pending G0 completion or owner `--skip-g0` authorization.
- **Item D — Strict Peak-Memory Verification (`6b18ca74126924c4c852120d`, `rtx-pro-6000`, `9m 54s`, `$0.4538` HF <= `$0.46` cap):** Incremental publishing saved complete results for both CUDA-graph profiles on `H3-QAT-4` (`expandable_segments:True`, `cudagraph=[1,2,4,8]`, `max_num_batched_tokens=1024`; optional `strict_8gib_eager` timed out at `9m 54s`):
  - **`strict_12gib_cudagraph` (`kv=4 GiB, ctx=16384`):** **PASSED STRICTLY BELOW `12,288 MiB`** — overall peak including startup + `torch.compile` + CUDA graphs (`0.09 GiB`) + `c=1` (`11,723 MiB`, `4.532 ms/tok`) + `c=32` (`11,763 MiB`, `32/32` complete) = **`11,887 MiB` (`11.61 GiB`, `+401 MiB` headroom)**, `187,848` KV tokens (`11.47x` concurrency @ 16k).
  - **`strict_8gib_cudagraph` (`kv=0.5 GiB, ctx=4096`):** Steady-state (`8,117 MiB`), `c=1` (`8,139 MiB`, `4.539 ms/tok`), and `c=32` (`8,165 MiB`, `32/32` complete, `1,677.3 tok/s`, `12,690` KV tokens / `3.10x` conc) ALL sat `< 8,192 MiB`, **but transient engine-init peak hit `8,747 MiB` (`+555 MiB` over 8 GiB, `-930 MiB` vs P0.3)**. Allocator-proxy disclosure preserved: NO claim of verified physical 8 GB consumer GPU compatibility.

### 2. Offline EdgeThink Adaptive Compute (EAC) Feasibility Audit (`$0.00`, `docs/WAVE2_EAC_OFFLINE_AUDIT.md`)
- Evaluated `8,190` archived 3-seed trajectories (`4,680` primary across `Stock BF16`, `Google W4 QAT`, `H3-Affine-4`, `H3-QAT-4` + `3,510` bonus controls `W4-4`, `H3-QAT-8`, `Stock W4 PTQ-8`) using exact `LocalGemma4Tokenizer` token IDs, gold-free extraction/voting, and grouped 5-fold problem-level CV (`scripts/edgethink/eac_offline_audit.py`, `6/6` CPU tests, `logs/eac/w2_eac_offline_audit.json`; all compute numbers labeled `OFFLINE_SIMULATION`).
- **Key Discoveries:**
  - **Within-problem brevity predicts correctness ONLY on our `shortest_natural_sft`-lineage quantized models (`dev_math` discordant items):** `H3-QAT-4` `+20.00 pp` lift (`68.6%` vs `48.6%` chance, `mean diff = -1,046.6 tok`, `sign-test p = 0.0019`), `H3-Affine-4` `+21.74 pp` (`p = 0.0114`), `W4-4` `+15.32 pp` (`p = 0.0076`) vs `Stock BF16` `0.00 pp` (`p = 0.644`) and `Google W4 QAT` `+1.67 pp` (`p = 0.154`).
  - **Gate Scorecard (`H3-QAT-4`):** Gate 1 (`>= +4 pp` math) **PASS** (`consensus_length_tiebreak` `+6.67 pp [+3.33, +10.22]` -> `63.33%`; `early_abort P=3072 eta=0.05` `+4.00 pp [+1.78, +6.67]` -> `60.67%`); Gate 2 (adaptive > random) **PASS at selective points** (`recoverability eta=0.16` `+1.37 pp [+0.21, +2.79]`; `MMLU-Pro` `+1.34 pp`); Gate 3 (BF16 accuracy at `<=` GPU-s) **CONDITIONAL/ISO-COMPUTE PASS** (`recoverability eta=0.08` `59.78%` rel / `59.56%` str at `2.152 s` = BF16 `2.152 s`; `early_abort P=3072 eta=0.05` `60.67%` rel / `60.44%` str at `2.268 s` `c=32` / `29.43 s` `c=1` vs BF16 `29.34 s` — **honest counter-evidence:** unconstrained `Stock BF16 + EAC` reaches `65.11%` at `2.78 s`, so `H3-QAT-4 + EAC`'s decisive advantage holds under `<= 12 GiB` memory constraints or `<= 2.2 s` single-shot BF16 budgets); Gate 4 (verifiable disagreements) **FAIL on `dev_math`** (`9/67 = 13.4%` answer-verifiable, `+1/150 = +0.67 pp` ceiling beyond consensus+length tiebreak -> narrow selective Baseten verification to computational STEM/equation tasks).
  - **MMLU-Pro gap:** `H3-QAT-4` `64.58% -> 66.39%` (`0.923 s < BF16 1.044 s`) -> `67.08%` (`52.9%` of gap to BF16 closed, beating `Google W4 QAT` `65.42%` which gained `+0.00 pp` from `K=3`).
  - **Verdict:** **CONDITIONAL GO** for costed post-freeze 3×3 live EAC comparison (`~$1.12` expected / `$1.60` HF + `$0.25` Baseten cap), scheduled strictly AFTER Thursday's standalone sealed eval and credential-free public reproduction.

### 3. Additional CPU Audits (`$0.00`)
- **Google W4 Tool-Schema Collapse (`docs/WAVE2_GOOGLE_W4_SCHEMA_AUDIT.md`):** Forensic trace audit of `eval_80` (`48.9%` vs `100%` on `pilot_20`) isolates genuine model format fragility (`H3-QAT-4` `0/34` vs `Google W4 QAT` `24/47` `schema_error`s: `21` missing `<|"|>` delimiters + `3` JSON double-quotes with stray trailing `$`) amplified by MCQ shift (`10% -> 28.8%`; `70.8%` of errors on MCQ) and multi-turn retries (`11` tasks -> `24` errors). Separate diagnostic lenient-parser ablation recovers only `12/24` (`12/24` still fail syntax/validation). Documented `9.1x`–`13.2x` cumulative input-token expansion under continuous tools (`H3-QAT-4` total I/O tok/correct `6,974 -> 9,703`), motivating selective controller-level verification.
- **Competition & EAC Eligibility (`docs/WAVE2_COMPETITION_AND_EAC_ELIGIBILITY.md`):** Verified authoritative `halo/competition` `ft-gemma` requirements (Dec 13, 11:59 PM PT cutoff; 3-seed judge reruns; fresh-item checks). Standalone single-shot checkpoint metrics (`H3-QAT-4`) MUST remain strictly primary and separate from EAC controller metrics (positioned as companion matched system research + `baseten` Best-Use track).


---

## Urgent Contamination Repair & Historical Integrity Audit (2026-12-09)

*Actual expenditure: **`$0.00`** across all providers (CPU-only). Zero access to `reference/`; zero execution of owner-only sealed checks; zero modifications to frozen datasets, checkpoints, protected files, or matching thresholds; `G0` remains disabled (`wave_g.dataset_sha256: null`); `final_review: false`.*

### 1. Verified Integration of `g0_contamination_check_repair.patch`
- Verified patch SHA-256 `5cebfec58520142d72224f22f6b516ca5293e8f7c94ebedba521b8d10af4f9a8` and applied cleanly on top of `e22a899a` (`7` tracked files: `docs/WAVE_G_G0_75STEP_PROTOCOL.md`, `scripts/edgethink/wave_g_{candidates,curated,sealed_check}.py`, `tests/edgethink/test_wave_g_{candidates,curated,sealed_check}.py`).
- Rebuilt `artifacts/wave_g_curated/g0_source_texts_v4.jsonl` via `python scripts/edgethink/wave_g_curated.py build-g0-source-texts --pin-v4 --report logs/wave_g_curated/g0_source_texts_v4_report.json`:
  - Output SHA-256: **`8e558ae6a6e81d4d7ed74e0e8d57b8b0f9b9a70e65b95a779d8b66efc61088f2`** (exact match to expected).
  - Coverage: `1,200` candidates, `1,200/1,200` fingerprints & dataset rows verified, `543/543` unwrapped math prompts recovered from `groups.jsonl` (`+4` outer-whitespace variants), **`1,747` candidate texts indexed**, `screen_hash_status = {"absent_with_source": 1200}`.
- Verified all frozen training artifacts byte-for-byte unchanged (`g0_training_rows_v4.jsonl` `ed685ff5...`, `g0_dataset_v4/rows.jsonl` `9b10f166...`, `g0_id_text_map_v4.jsonl` `b0702dab...`, `g1_training_rows_v4.jsonl` `df66969c...`, `g1_dataset_v4/rows.jsonl` `eaf423ab...`).
- Updated owner-only 5-part PowerShell block in `docs/WAVE_G_G0_75STEP_PROTOCOL.md` (`MATH-500` 500, `AIME 2024` 30, `AIME 2025` 30, `AIME 2026` 30, isolated `dev_math` 150; strict assertions `kept=1200`, `candidate_texts_indexed=1747`, `excluded=0`, `overlapSum=0`).

### 2. Historical Contamination Exposure Audit (`docs/HISTORICAL_CONTAMINATION_AUDIT.md`)
- Audited every training, replay, calibration, and completion-generator stage contributing to Flagship `H3-QAT-4` and failed `G1 v4`.
- **Confirmed contamination to date: `0` verified overlaps.** `H3-QAT-4`'s upstream `train_math` (`2,500`) and `train_math_v4` (`4,200`) splits passed 3-level `data.dedup` (`exact`, `normalized`, `fuzzy_13gram`) on raw unwrapped prompts (unaffected by the `wave_g_candidates.py` hashless bug).
- **Remaining coverage gaps / defects requiring owner-only 5-level verification before flagship release clearance:**
  1. Flagship `H3-QAT-4` & `conv_w4_23` (`shortest_natural_sft` train `4,612` rows + held-out test `137` rows) and Wave C `calibration_rows.jsonl` (`172` rows) were never scanned under Wave G's 2 stricter levels (`near_duplicate` + `structural`).
  2. Failed `G1 v4` (`1,200` rows, NOT flagship) was directly affected during its local `reference/` check (`sealed_g1_training_rows_v4.json`, `text_hash: {"absent": 1200}`, run without `--source-texts`), leaving its `543` wrapped new rows (`220` math incl. `25` `< 13`-word prompts, `242` chem, `81` phys) checked only wrapped locally (partially mitigated by public-HF 5-level raw-text screening in `decontam_report.json`).
- Built deterministic read-only audit bundle builder `scripts/edgethink/build_historical_audit_bundles.py` + synthetic E2E tests `tests/edgethink/test_historical_audit_bundles.py`, generating 3 verified owner-only bundles (`logs/wave_g_curated/historical_audit_bundles_report.json`):
  - `h3_sft_train_4612`: `4,612` candidates (`9f0e1f98...`), `1,419/1,419` raw math prompts recovered (`f71c111b...`), **`6,069`** candidate texts indexed.
  - `h3_cal172_and_test137`: `309` candidates (`5e953614...`), `93/93` math unwrapped (`b234cb37...`), **`402`** candidate texts indexed.
  - `g1_v4_1200`: frozen `g1_training_rows_v4.jsonl` (`df66969c...`) + reconstructed `g1_source_texts_v4.jsonl` (`10d58b35...`, `543/543` raw texts recovered), **`1,985`** candidate texts indexed.
- **Verification:** `pytest tests/edgethink/test_historical_audit_bundles.py tests/edgethink/test_wave_g_candidates.py tests/edgethink/test_wave_g_curated.py tests/edgethink/test_wave_g_sealed_check.py -q` -> **`81 passed in 42.24s`**; `gate12_probe.py check-env` -> **`13/13` repo checks PASS** (`protected_files_unmodified`, `final_review_not_set`, `no_obvious_secrets`, `size_under_100mb`).


---

## G0 v4 `dev_math` Near-Duplicate Remediation -> G0 v5 & Paste-Safe PowerShell Protocol (2026-12-09)

*Actual expenditure: **`$0.00`** (CPU-only). Zero access to `reference/`; zero execution of owner-only sealed checks; `G0` remains disabled (`configs/edgethink/wave_g_g0_curated.yaml` retains `dataset_sha256: null`); `final_review: false`; all original `G0 v4` artifacts, reports, and historical audit bundles preserved byte-for-byte.*

- **Owner `G0 v4` 5-Part Check Results (`be8b72e9`):** `MATH-500` (`6ffa3e21...`, `500` refs) PASS (`1,200/1,200`, `0` overlaps); `AIME 2024/2025/2026` (`b6b1c9fc...`, `30` refs each) PASS (`1,200/1,200`, `0` overlaps each); **`dev_math`** (`7b8da667...`, `150` refs) **FAIL** (`1,199/1,200`, `1` `excluded_overlap`: `near_duplicate=1`, `exact/normalized/fuzzy_13gram/structural=0`).
- **Flagged Candidate (identified from sanitized report + non-sealed training files only):** `sft20a/train_math_v4/38597/g1` (row index `744`, `seed=42` draw pos `544`, `473` supervised / `516` rendered tok, raw 12-word prompt `'How many distinct arrangements of the letters in the word "monkey"\' are there?'`, wrapped `text_sha256` `9e14381b...`). Also present in `shortest_natural_sft` `train` (`h3_sft_train_4612`); NOT in `G1 v4`, NOT in `calibration_rows`, `0` overlaps vs `MATH-500`/`AIME 2024–2026`. Added owner-only terminal adjudication snippet (Section 4A of `docs/WAVE_G_G0_75STEP_PROTOCOL.md`) and updated `docs/HISTORICAL_CONTAMINATION_AUDIT.md`.
- **Minimal Deterministic Decontaminated Revision (`G0 v5`):** Implemented `finalize-g0` in `scripts/edgethink/wave_g_curated.py` and built `G0 v5` by replacing index `744` **in-place** with the next distinct already-cleared base replay row in `salted_order(REPLAY_SALT, id)` order (`instruction_following/personas_IF_7rb3xv8vyxovjw1zicqn1tkp/off#repeat4`, `44` supervised / `159` rendered tok, verified `"keep"` in all 5 `G0 v4` checks and `sealed_g1_training_rows_v4.json`, max multiplicity `2`, zero new unchecked text):
  - `g0_dataset_v5` `dataset_sha256`: **`9736b24615c6326d8d8d7c9a9ed4708f847548a1cff35bbad193689039b5b57e`** (`wave_g_train.check_arm` -> `0` problems, original 150-step cosine schedule preserved).
  - `g0_training_rows_v5.jsonl`: `121016b42850709b09cb6b5820672dbb87d36c5f0bc7eb7e889d5701f2281391`.
  - `g0_id_text_map_v5.jsonl`: `154275039c421f1613c093153e87f2f8e23c29454e8bde1af3af054f6c73bcec`.
  - `g0_source_texts_v5.jsonl`: `ed04f27c13371bdd49b4831349e80311049a50ad4b307cc846ded80d02020164` (`1,200` candidates, `542` raw math prompts recovered + `4` whitespace variants, **`1,746` candidate texts indexed**).
  - `g0_dataset_v5/rows.jsonl`: `70505100a27934ad93988f85c6f2837505546bf5d0992cab7b341dcfb7be2391`.
  - **Exposure impact:** Full-epoch `1,216,337` supervised tok (`-429` vs `G0 v4`, **`+1.924%` vs `G1 v4`**, inside `<= 2.0%` tol; `542` math / `658` replay); exact `seed=42` first-half `626,547` total tok (`599/600` identical rows vs `G0 v4`; non-replay math `423,582` = **`+0.681%` vs `G1 v4`**, improved from `+0.794%`).
- **Paste-Safe PowerShell Fix & Synthetic Failing-Fixture Verification:** Wrapped all owner PowerShell check blocks in single `& { ... }` invocations with explicit `if ($failures.Count -gt 0 -or $passedCount -ne $allChecks.Count) { Write-Host "FAIL: ..."; throw ... } else { Write-Host "PASS: ..." }` gates. Verified live under Windows PowerShell 5.1 in BOTH `-File` and interactive stdin paste modes (`test_powershell_g0_protocol_never_prints_pass_on_synthetic_failing_fixture`): failing fixture exits non-zero, prints `FAIL: ... dev_math (4/5 passed)`, and NEVER prints `PASS:` or `checks cleared`.
- **Verification:** `pytest tests/edgethink/test_wave_g_sealed_check.py tests/edgethink/test_wave_g_curated.py tests/edgethink/test_wave_g_candidates.py tests/edgethink/test_historical_audit_bundles.py -q` -> **`83 passed`**; `gate12_probe.py check-env` -> **`13/13` repo checks PASS**.


---

## Historical Contamination Audit Closure, Owner Manual Adjudication & Sensitivity Analysis (2026-12-09)

*Actual expenditure: **`$0.00`** (CPU-only, isolated worktree `work-hist-adjudication`). Zero agent access to `reference/`; zero retraining, recalibration, or checkpoint weight edits; zero modifications to original automated flags, matching thresholds, or evaluation denominators (`n = 137` held-out test, `n = 150` `dev_math`); zero edits to `configs/edgethink/wave_g_g0_curated.yaml` (`G0 v5` managed separately by the main agent); `final_review: false`.*

- **Completed 5-Level Owner Audit (25/25 Runs Verified, All 11 Hash Pins Matched):**
  - `h3_sft_train` (`4,612` rows, `6,069` texts): all 4 sealed checks (`MATH-500` `944ec993...`, `AIME 24/25/26` `aa782acc...`) **PASS** (`0` overlaps); `dev_math` (`3b9a8bb5...`) **REVIEW** (`1` `near_duplicate`: `sft20a/train_math_v4/38597/g1`).
  - `h3_cal_test` (`309` rows = `172` Wave C cal + `137` held-out test, `402` texts): `MATH-500` (`1dfd3733...`) **REVIEW** (`1` `near_duplicate`: `sft_test::train_math/35022/s0`); other 4 checks (`AIME 24/25/26` `0cdd29e2...`, `dev_math` `866a62c5...`) **PASS**.
  - `g1_v4` (`1,200` rows, `1,985` texts): **5/5 PASS** (`7423888f...`, `0035b371...`, `c80960dc...`, `0` exclusions), closing the earlier wrapped-only `sealed_g1_training_rows_v4.json` audit gap.
  - `g0_v4` (`1,200` rows, `1,747` texts): 4 sealed checks **PASS**, `dev_math` (`7b8da667...`) **FAIL** (`1` `near_duplicate`: `sft20a/train_math_v4/38597/g1`).
  - `g0_v5` (`1,200` rows, `1,746` texts, `9736b246...`): **5/5 PASS** (`9ed6a74e...`, `5aec339b...`, `9eae60b8...`, `0` exclusions).
  - Across all 25 runs: `exact = 0`, `normalized = 0`, `fuzzy_13gram = 0`, `structural = 0`.
- **Non-Sealed Provenance & Exposure Findings (`docs/HISTORICAL_CONTAMINATION_AUDIT.md`, Section 7):**
  - `sft_test::train_math/35022/s0` (`MATH-500` flag) originated **100% from the `137` held-out test rows (`shortest_natural_sft/dataset[test]` row `4`, `1,688/190,655 = 0.8854%` sup tok; also diagnostic `probe_rows.jsonl` row `12`) and `0%` from the `172` Wave C activation calibration rows (`calibration_rows.jsonl`)** — strictly **zero** gradient, parameter, or PTQ calibration exposure across `conv_w4_23`, `H3-Affine-4`, `H3-QAT-4`, `Pilot B1`, and `G1 v4`.
  - `sft20a/train_math_v4/38597/g1` (`h3_sft_train` & `g0_v4` `dev_math` flags) is **byte-for-byte identical** across both bundles (`h3_sft_train` idx `3716`, `g0_v4` idx `744`) and hits the exact same `dev_math` reference record. Exact `torch.randperm(4612, seed=42)` replay (verified to `0`-token error against logged GPU `num_unmasked_output_tokens_seen` at steps 50 and 301) shows it trained **once** at `conv_w4_23` step `301/350` (`lr = 1.373e-7`, `473 / 3,307,137 = 0.0143%` tokens) and was **never drawn during Wave D `H3-QAT-4`'s 250 steps** (`draw_pos 2,400 >= 2,000`, inherited only via `conv_w4_23` step-350 initialization).
- **Owner-Only Manual Adjudication (`2026-12-09T05:52:24Z`):** Implemented `scripts/edgethink/adjudicate_historical_contamination.py` + `tests/edgethink/test_adjudicate_historical_contamination.py` (`6/6` CPU tests passing, strict stderr/stdout separation, closed-vocabulary schema allowlist, and zero-leakage guard). Owner executed locally against all 11 pinned hashes -> `logs/historical_audit/owner_adjudication_sanitized.json` (SHA-256 **`2d2ae878102162462e29e98b5b5a285e8bbf1c0dca47717837ca105a6663bb22`**): **all 3 cases (`2` unique pairs) classified as `template_similarity` with `same_answer_or_isomorphic: no`** (`h3_sft_train_dev_math` & `g0_v4_dev_math`: `jaccard = 0.5000`, `containment = 0.6667`, `cross_case_equivalence = 4/4 true`; `h3_cal_test_math500`: `jaccard = 0.8000`, `containment = 0.8889`); **`0` genuine duplicates, `0` materially equivalent problems, `0` unresolved cases**.
- **Sensitivity Analyses (`docs/HISTORICAL_CONTAMINATION_AUDIT.md`, Section 9 — Demonstrated vs. Assumptions):**
  - *Continuation gates & diagnostic KL (`train_math/35022/s0`):* Exact P0.2 Track-2 packed LOO (`137 -> 136`, in-place batch-2 drop preserving the remaining 68 pairs) changes `h3_qat_4 - h3_affine_4` by `-0.000034` nats (`-0.36%`, gain slightly larger) and `g1_cur1 - h3_qat_4` by `-0.000471` nats (`-1.19%`). Flipping `H3-QAT-4`'s step-125 continuation gate (`Δ = -0.002234` nats) requires a single-row drop `<= -0.2008` nats (`HF batch-2`) to `<= -0.3060` nats (`row-avg`), mathematically impossible from row 4's measured packed step-0 NLL (`0.153517` nats >= 0; actual 250-step shift `-0.004883` nats); flipping `G1 v4`'s step-75 stop gate (`+0.039058` nats) requires `>= +3.51` to `+5.35` nats (`55x–83x` larger than actual `+0.0643` nats). Exact 31-row `probe_kl.json` LOO preserves the exact 6-model ranking. *(Assumption disclosed: per-row step-125 BF16-PLE loss was not logged separately; step-0/250/75 per-row NLLs come from packed PLE-INT4 `p02_run3`.)*
  - *Historical `dev_math` & offline EAC (`sft20a/train_math_v4/38597/g1`):* Adjudicated non-contaminating (`template_similarity`), so `n = 150` stays canonical. Under an adversarial worst-case `n = 150 -> 149` LOO bound (`<= 0.67 pp` single-arm, `<= 0.77 pp` paired; sealed item ID unknown to agents and EAC 5-fold OOF weights not re-fit), `H3-QAT-4 vs Google W4 QAT` strict (`+16.89 pp -> [+16.33, +17.67] pp`, `p_holm = 0.0024`), `G1 v4 NOT QUALIFIED` (`-14.00 pp -> [-14.77, -13.42] pp`), EAC within-problem brevity (`H3-QAT-4` `27/35 -> 26/34`, `p = 0.0029 < 0.01`; `H3-Affine-4` `p = 0.0161`; `W4-4` `p = 0.0113`), EAC Gate 1 (`consensus_length_tiebreak >= +6.04 pp`), and EAC Gate 3 (`early_abort P=3072 >= 60.40%`) all remain invariant; marginal CI lower bounds (`H3-QAT-4 vs Stock BF16` strict `+0.22 pp`, EAC Gate 2 `eta=0.16` `+0.21 pp`) and marginal Gate-1 `eta=0.05` points (`+4.22/+4.00 pp`) are transparently disclosed.
- **Disposition:** Historical contamination audit gate **CLEARED** for Flagship `H3-QAT-4`; zero retraining or checkpoint edits needed; `final_review: false` pending explicit owner authorization (`G0 v5` separately cleared 5/5 checks and is managed by the main agent without conflict).


---

## Wednesday Overnight Research Campaign — G0 v5, Item C Style-Controlled Likelihood, EAC Follow-Up & Historical Patch Integration (2026-12-09)

*Actual campaign expenditure: **`$3.6040` HF** (`$2.9127` G0 v5 + `$0.6913` Item C, well inside `$4.70` G0 / `$0.78` Item C / `$5.48` aggregate HF caps), **`~$0.008` Modal** (`36.9s` CPU archival, inside `$0.25` Modal cap), **`$0.00` Baseten**, **`$0.00` personal**. Zero protected or final-validation reserves touched (`$20/$16` HF, `$30/$9` Modal, `$30` personal intact). Active HF jobs: `0`; active Modal tasks: `0`. Live storage: HF bucket `69.081 GB` (`< 80.0 GB`), private HF repos `17.840 GB` (`3 × 5.947 GB`), total HF private `86.921 GB` (`< 95.0 GB`). `final_review: false`; zero `reference/` access; zero public uploads.*

### 1. G0 v5 Matched 75-Step On-Policy Continuation (`docs/G0_V5_RESULTS_REPORT.md`)
- **Pre-launch binding:** Verified all 5 owner contamination reports (`sealed_g0_v5_{math500,aime2024,aime2025,aime2026,dev_math}.json`) against owner SHA-256 digests (`9ed6a74e...`, `5aec339b...` ×3, `9eae60b8...`; `1,200/1,200` kept, `1,746` texts indexed, `740/740` refs, `0` overlaps) and pinned `configs/edgethink/wave_g_g0_curated.yaml` to `g0_dataset_v5` (`9736b246...`, commit `311cc9a2`).
- **Training (`6b18ef886c859043115365b6`, HF `h200`, `1,243s`, `$1.7264` HF):** Native Halo `DistributedSFTTrainer` + `AdamWBF16`, `--stop-at-pause` at step 75 of original 150-step cosine (`lr=2e-6`, `warmup=11`, `lr_75=1.1464e-6`, `seed=42`, incumbent master `c109dac1...`, fixed W3 `g=32` `3049efa3...`). Exact in-run exposure `626,547` supervised tokens (`+4.263%` vs G1 v4's `600,927`, disclosed). Held-out loss decreased monotonically (`0.3859 -> 0.3855 -> 0.3848 -> 0.3842`, `-0.00173` nats vs G1's `+0.0391`), in-run screen math `41.67% -> 45.83%`, MCQ `50.00% -> 52.08%`, `gate.decision: continue`, `0` non-finite grads, `84/84` W3 affine buffers identical, `1,818` frozen stock tensors intact. Output master `decoder_master.safetensors` (`7,780,467,752` B, SHA-256 `d5f516aa663cbdefa974234f290cead9304fa20e3d2c2a8e71212336fa2b24d1`), `final_snap_sha256: f06963fd758e671a06b23c92f0878ae1f3ce3064d797a9c9772dd251e443691e`.
- **Modal archival & storage-safe native deploy (`6b18f57d126924c4c85255bf`, HF `rtx-pro-6000`, `1,223s`, `$0.9342` HF):** Archived continuous master to Modal Volume `edgethink-runs:/masters/wave_g_g0_cur1/decoder_master.safetensors` (`27.2s`, SHA-256 verified, `~$0.008` Modal; `logs/wave_g_curated/modal_migrate_g0_v5_master.json`), packed `h3_qat_ple_int4` (`5,914,469,108` B, `5.5083 GiB`, `model.safetensors` SHA-256 `85c3304d576f11b5abdd83bcb12e5a1e97e6bc7be703a50e9058eae15f8b94ff`, `verify-packed` exact match `f06963fd...`, `5.97 GiB` loaded VRAM, `HummingLinearKernel` + `MarlinLinearKernel`), deleted redundant HF bucket master automatically, and persisted private `johannn05/edgethink-g0-cur1-packed` (`5.947 GB`).
- **Frozen 710 Seed-0 (`logs/wave_g_curated/g0_v5_seed0_comparison.json`):** `dev_math` strict `54.67%` (`82/150`, vs H3-QAT-4 `56.67%` [`-2.00 pp`, McNemar `p=0.690`], vs G1 v4 `42.67%` [**`+12.00 pp`, `p=0.0079`**]); relaxed `54.67%` (`82/150`, vs G1 `43.33%` [`+11.33 pp`, `p=0.0115`]); `MMLU-Pro` `62.50%` (`150/240`, ties H3-QAT-4, `+4.17 pp` vs G1); `IFEval` `79.38%` (`127/160`, `-2.50 pp` vs H3-QAT-4); `BFCL` `88.13%` (`141/160`, `-0.63 pp` vs H3-QAT-4). All 4 retention floors PASSED.
- **Independent `validation_160_v2` (`6b18fb86126924c4c8525a26`, HF `rtx-pro-6000`, `326s`, `$0.2490` HF + `$0.0031` prior 4s tarball-race abort):** **`80/160` (`50.00%`) vs incumbent `H3-QAT-4` `73/160` (`45.63%`)** — **`+7/160` (`+4.38 pp`, `16` rescues vs `9` regressions, 95% CI `[-1.88, +10.62 pp]`, McNemar `p=0.2295`)**, `math 29/80` (`+5`, `p=0.227`), `stem 51/80` (`+2`, `p=0.791`), `0` failed requests, `30` truncated, mean `2,923.1` tok (`-1.56%` vs `2,969.4`).
- **Promotion-gate verdict:** **PASS (all prespecified screening gates cleared) -> eligible for separately authorized multi-seed confirmation (`$0.87` expected / `$1.47` HF cap for Frozen 710 seeds 1–2 + optional `val160_v2` seed 2); DO NOT promote on single seed (`p=0.23` on `val160_v2`, `-2.00 pp` Seed-0 `dev_math`). Keep `H3-QAT-4` as immutable default flagship unless owner authorizes confirmation before Wednesday evening freeze.**

### 2. Item C Style-Controlled Predictive Likelihood (`docs/ITEM_C_STYLE_LIKELIHOOD_REPORT.md`)
- Executed across 6 core models (`stock_bf16`, `google_w4_qat`, `w4_4`, `h3_affine_4`, `h3_qat_4`, `g1_cur1`) on frozen independent 60-item corpus (`b0619e5a...`, `0` overlaps with all project sets) for `$0.6913` HF (`6b18fae2...` `$0.2475` + `6b18fd57...` `$0.4438`; fixed vLLM `EngineCore` C++ exit hang via `os._exit(0)` in `625fb1a0`). Stopped strictly below `$0.78` / `17m` hard cap (`g0_cont1` hit `600s` budget guard after `h3_affine_4`; `$0.0887` remaining < `$0.0917` for a `2m` job).
- **Finding:** All 6 per-model canaries passed (`0.0135`–`0.1785 bpt`). Full-solution & equation BPT are dominated by surface style (`Style B - Style A` = `+0.52` to `+0.72 bpt` within every model; failed `G1 v4` scored the *lowest* full-solution BPT `1.4843` vs `Stock BF16` `2.4072` and `H3-QAT-4` `2.4134`, while QAT recovery `H3-QAT-4 - H3-Affine-4` *increased* full-solution BPT by `+0.287 bpt`). Conversely, `final_answer_tokens` conditional BPT tracks behavioral ordering (`Stock BF16 0.00291` < `W4-4 0.00616` ≈ `H3-QAT-4 0.00689` < `G1 v4 0.00978` < `H3-Affine-4 0.01380` < `Google W4 QAT 0.01595`), with the caveat that canary prefix error exceeds the tiny `0.003`–`0.016 bpt` answer-token magnitudes.

### 3. EAC Scientific Follow-Up, Live Design & Historical Audit Integration (`$0.00` CPU)
- **EAC (`scripts/edgethink/eac_scientific_followup.py`, `docs/EAC_SCIENTIFIC_FOLLOWUP_AND_LIVE_DESIGN.md`):** Decomposed `+20 pp` brevity signal across `8,190` archived trajectories: truncation avoidance explains ~2/3 of `H3-QAT-4`'s headline lift (`+20.00 pp -> +6.41 pp [-14.1, +25.6]` on complete non-truncated items, mean `-539 tok`), while within-problem conditional fixed-effects logit confirms significant negative `log_tokens` strictly on the 3 INT4-PLE `shortest_natural_sft` models (`H3-QAT-4 -0.990`, `H3-Affine-4 -0.791`, `W4-4 -1.067`) and on `0/3` non-SFT baselines (`Stock BF16 -0.245 NS`, `Google W4 QAT +0.248 NS`). **Individual policy scorecard (zero pooling): NO single operating point simultaneously clears all 3 gates**; closest is `early_abort_P3072 (eta=0.05)` (`60.67%` [`+4.00 pp`], `+1.65 pp [-0.14, +3.66]` vs rand, `2.268s` `c=32` / `29.43s` `c=1` vs BF16 `2.152s`/`29.34s`). Designed native prefix-cached 2-stage `P=3072` live pilot (`40` fresh items, `$0.86` est / `$1.20` HF + `$0.15` Baseten cap; conditional `120`-item expansion `$1.73` est / `$2.20` HF + `$0.25` Baseten cap; strictly post-Thursday).
- **Historical Audit Integration:** Cleanly applied `../halo-private-adj/historical_contamination_adjudication_integration.patch` (`bf218486...`), copied sanitized adjudication `logs/historical_audit/owner_adjudication_sanitized.json` (`2d2ae878...`), passed `6/6` tests in `test_adjudicate_historical_contamination.py`.


---

## Wednesday Final Pre-Freeze Confirmation Campaign — G0 v5 3-Seed Confirmation, Complete 7-Model Item C & Release Readiness (2026-12-09)

*Actual campaign expenditure: **`$0.8937` HF** (`$0.8074` G0/H3 confirmation [`46.1%` of `$1.75` cap] + `$0.0863` Item C `g0_cont1` [`34.5%` of `$0.25` cap]; `44.7%` of `$2.00` aggregate HF cap; `$1.1063` unused), **`$0.00` Modal**, **`$0.00` Baseten**, **`$0.00` personal**. Reconciled remaining dev balances: HF **`~$3.31`**, Modal **`~$8.78`**, Baseten **`~$99.40`**. All protected reserves (`$20` HF / `$30` Modal), dedicated final-validation reserves (`$16` HF / `$9` Modal), and `$30` personal funds untouched. Active HF jobs: `0`; active Modal tasks: `0`. Live storage: HF bucket `69.196 GB` (`< 80.0 GB`), private HF repos `17.840 GB`, total HF private `87.036 GB` (`< 95.0 GB`). `final_review: false`; zero `reference/` access; zero public publishing.*

### 1. Locked Pre-Execution Confirmation Protocol & Batched Multi-Seed Execution (`docs/G0_V5_CONFIRMATION_PROTOCOL.md`, `scripts/edgethink/wave_g_confirm_eval.py`)
- Locked exact promotion criteria, retention floors, practical gain margins, and problem-clustered bootstrap methodology in commit `750a5603` strictly before launching any GPU job. Froze `artifacts/wave_g2/validation_160_v2_requests_seed1.jsonl` (`seed = 9,400,000 + idx`, SHA-256 `bab2a130...`) and eliminated concurrent tarball collisions in `hf_jobs_bundle.py`.
- **`6b194f7f126924c4c852af2d` (`edgethink-g0-v5-confirm`, `rtx-pro-6000`, `726s`, `$0.5546` HF):** Executed `G0 v5` (`85c3304d...`) Frozen 710 Seeds 1 & 2 (`710 × 2`) and `validation_160_v2` Seed 1 (`160`) in **ONE** unmodified `vllm serve` session (`195.2s` ready, `5.81 GiB` weights, `0` errors/mismatches).
- **`6b194f7d126924c4c852af2b` (`edgethink-h3-qat-4-val160-s1`, `rtx-pro-6000`, `331s`, `$0.2528` HF):** Matched `H3-QAT-4` (`83f8829e...`) `validation_160_v2` Seed 1 (`0` errors/mismatches).
- **Results (`logs/wave_g_curated/g0_v5_confirm_summary.json`):**
  - *3-seed Frozen 710 (`G0 v5` vs `H3-QAT-4`):* `dev_math` strict `56.89%` (`54.67/57.33/58.67%`) vs `56.44%` (`+0.44 pp [-3.11, +3.78]`, `p=0.897`); `dev_math` relaxed `56.89%` vs `56.67%` (`+0.22 pp [-3.33, +3.78]`, `p=1.000`); relaxed TPC `6,289.9` vs `6,487.1` (`-3.0%`); truncation `6.67%` vs `8.89%`; `MMLU-Pro` `63.19%` vs `64.58%` (`-1.39 pp [-4.31, +1.53]`, `p=0.410`; STEM `+0.30 pp`); `IFEval` `81.46%` vs `83.12%` (`-1.67 pp [-5.00, +1.67]`, `p=0.398`); `BFCL` `87.92%` vs `88.75%` (`-0.83 pp [-2.71, +0.83]`, `p=0.485`).
  - *2-seed `validation_160_v2`:* Overall `49.06%` (`157/320`; `50.00 / 48.12%`) vs `46.25%` (`148/320`; `45.62 / 46.88%`) = **`+2.81 pp [-0.94, +6.56]`**, `p=0.2148` (Seed 0 `+4.38 pp`, Seed 1 `+1.25 pp`; Math `+3.75 pp`, STEM `+1.87 pp`).
  - **Locked Gate Verdict:** Gate A PASS (`8/8`), Gate B PASS (`2/2`), **Gate C FAIL (`4/5`: failed `val160_statistically_non_inconclusive`)** -> **`RETAIN_H3_QAT_4_FLAGSHIP`** (factoring in inconclusive capability margin, mild general-retention softness, `H3-QAT-4`'s existing B200 verification, and simpler 1-stage lineage).

### 2. Complete 7-Model Item C & Final-Answer Precision Probe (`docs/ITEM_C_STYLE_LIKELIHOOD_REPORT.md`)
- **`6b194f7c6c8590431153d1c9` (`edgethink-w2-style-style-run1-g0`, `rtx-pro-6000`, `113s`, `$0.0863` HF <= `$0.25` cap):** Scored `g0_cont1` (`full=2.3495 bpt`, `eq=1.1068 bpt`, `ans=0.00614 bpt`, `Style B - A = +0.6887 [+0.5378, +0.8822]`, canary passed `0.1794 bpt`) and merged all 7 models (`logs/predictive_compression/w2_style_controlled_7model_summary.json`).
- **Direct packed-kernel final-answer precision probe (`30/30` final-answer positions across `20` items on `g0_cont1`):** `prompt_lp1_vs_lp5 max = 0.000418 bpt`; prefix-step decode vs `prompt_logprobs=1` **`mean abs = 0.0000539 bpt`**, **`RMS = 0.000119 bpt`**, **`max = 0.000516 bpt`**, **`bias = +0.0000161 bpt`** (`~3,300x` smaller than open-prose canary error due to softmax saturation). Resolves larger contrasts (`H3-QAT-4 vs Google W4 QAT` `-0.00906 bpt`, `H3-QAT-4 vs H3-Affine-4` `-0.00690 bpt`, `G0 v5 vs G1 v4` `-0.00364 bpt`, `G1 v4 vs H3-QAT-4` `+0.00288 bpt`); leaves near-tied `G0 v5 vs H3-QAT-4` (`-0.00075 bpt`, CI crosses `0`) and `H3-QAT-4 vs W4-4` (`+0.00073 bpt`, CI crosses `0`) strictly **exploratory**.

### 3. Scientific Framing Corrections, Historical Bounds & Public-Release Readiness (`$0.00` CPU)
- Updated `docs/G0_V5_RESULTS_REPORT.md`, `docs/EAC_SCIENTIFIC_FOLLOWUP_AND_LIVE_DESIGN.md`, and created `docs/SCIENTIFIC_CLAIMS_AND_WRITEUP_GUARDRAILS.md`: corrected `G0` causal framing (earlier student-lineage traces, tested recipe comparison rather than isolated shock), labeled 40-item live EAC pilot an engineering feasibility study, added Arm 5a controller-only vs Arm 5b + selective `BasetenSandbox` ablation, revised live EAC cost model using measured `eval80_run1` startups (`9.21m` across 3 models) and straggler-inclusive batched throughput (`$1.60` expected / `$2.10` HF cap for 3-model pilot; `$1.12` / `$1.50` 2-model option), and added mandatory G0 recalibration rule if ever promoted.
- Independently verified explicit per-example held-out continuation-gate impossibility bounds (`logs/historical_audit/heldout_gate_bounds_verified.json`) from `p02_run3/*_compression.json::track2.per_example[4]`: row `4` (`0.1535` nats step 0, `0.1486` nats step 250) mathematically cannot flip Wave D step-125 (`max drop 0.001708 < 0.002234`) or `G0 v5` step-75 (`0.001654 < 0.001733`) under `NLL >= 0` across all 3 weightings, with packed-vs-BF16 PLE caveat disclosed.
- Created `docs/PUBLIC_RELEASE_READINESS_AND_CARDS.md`, `docs/release_drafts/HF_MODEL_CARD_DRAFT.md`, and `docs/release_drafts/HF_DATASET_CARD_DRAFT.md` (zero public uploads); verified `competition/submission.yaml` exact key parity vs `halo/competition` (`0` missing/extra keys, `final_review: false`); local regex secret scan `0/163` files; noted Docker Desktop daemon stopped so owner must run `trufflehog` locally once Docker Desktop is started.







---

## 2026-12-09 (Wednesday Formal Flagship Freeze, Release Staging, Blinded Baseten Audit Pilot & Post-Freeze Recovery Spec)

*Authorized spend this turn: **`$0.9221` Baseten Model APIs** of `$2.20` cap (`41.9%`; `$1.2779` unused), **`$0.00` HF**, **`$0.00` Modal**, **`$0.00` Baseten Sandbox**, **`$0.00` personal**. Zero GPU jobs, zero training, zero sealed `reference/` access, zero public publishing, `final_review: false`, strictly pinned on Halo 1.3.0 / `base_commit e4048dd7cbbfbc71dacf58281fa0f9063675af9f`.*

### 1. Formal Standalone Flagship Freeze & Release Staging (`$0.00`)
- **Formally FROZEN Standalone Flagship:** **`H3-QAT-4`** (`johannn05/edgethink-h3-qat-4-fallback`, `model.safetensors` SHA-256 `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`, `5,914,469,108` B serialized, `5.97 GiB` loaded, B200-verified, single-stage Wave D lineage). Pre-freeze model-weight training formally **CLOSED** (`G1 v4` and `G0 v5` preserved as archived controls; fresh H3 SMPO and native offline privileged-context self-distillation retained as untested future work—noting Prompt 21D ran on earlier `Arm B-350`, not `H3-QAT-4`).
- Updated `configs/edgethink/final_evaluation_manifest.json`, `competition/submission.yaml` (`0` missing/extra keys vs `halo/competition` tip, `final_review: false`, `partner_tracks: ["modal", "baseten"]`), `competition/SUBMISSION.md`, `docs/release_drafts/HF_MODEL_CARD_DRAFT.md`, `docs/release_drafts/HF_DATASET_CARD_DRAFT.md`, and `docs/PUBLIC_RELEASE_READINESS_AND_CARDS.md` with exact frozen standalone single-shot Thursday sealed evaluation settings, Frozen 710 adaptive selection-bias disclosure, non-overclaiming sealed/contamination wording, redistribution-vs-pointer resolution, and copy-paste owner CLI checklists (`trufflehog`, public HF publish, credential-free `reproduce_eval.py`, Thursday 3-seed sealed `MATH-500` + `AIME 2024–2026`).
- Verified authoritative Halo competition rules for private coding-agent trajectories `> 10 MB` (`AGENTS.md:106,136` + `halo/competition:competition/submission.yaml:142-151`): sanitized archives `> 10 MB` MUST be `trufflehog`-scanned, redacted, compressed, and hosted on a **public** HF repo (private HF repos cannot be read by judges). Staged Antigravity transcript (`5.04 MB`, `0` local regex hits) outside git history at `../edgethink_trajectories_staging/` and inventoried local Claude Code sessions (`5` files, `114.04 MB` raw) in `logs/release/trajectory_bundle_manifest.json`.

### 2. Blinded 200-Trajectory Behavioral Error-Classification Pilot (`$0.9221` Baseten Model APIs <= `$2.20` cap)
- Implemented `scripts/edgethink/mechanistic_error_audit.py` + `tests/edgethink/test_mechanistic_error_audit.py` (`3/3` passed) and ran the live blinded pilot (`logs/mechanistic_audit/pilot200_summary.json`, `docs/MECHANISTIC_AUDIT_PILOT_200_REPORT.md`):
  - **Pre-transmission gate PASSED (`0` violations):** Verified Baseten Model APIs ZDR & no-training-on-customer-data terms and approved non-sealed sources (`140` `dev_math` across all 7 models incl. `G0 v5` & `G1 v4` + `60` `val160_v2` across `H3-QAT-4` vs `G0 v5`); zero sealed items, zero quarantined NuminaMath human solutions, zero model names/hashes/gold scores transmitted.
  - **Spend (`250/250` HTTP 200, `233.2 s`):** `DeepSeek-V4.1-Flash` (`N=200`, `200/200` valid JSON, `0` unclassifiable, `3` ambiguous, `104/112` error quotes matched): **`$0.4984`**; `DeepSeek-V4-Pro-0813` (`N=50`, `44/50` valid JSON, `6/50` length-truncated at `max_tokens=2048`): **`$0.4237`**; total **`$0.9221`**.
  - **Agreement (`Flash` vs `Pro`):** Strict intent-to-treat `N=50` **`82.0%`** raw agreement, **Cohen's κ = `0.7537` (`95% CI [0.6071, 0.8823]`)**, coarse `valid vs error` `92.0%` / κ `0.8387`; on the `N=44` cleanly parsed pairs, **`93.18%`** (`41/44`), **Cohen's κ = `0.9003` (`95% CI [0.7742, 1.0000]`)** (`logic_leap` `1.00`, `loop_degeneration` `1.00`, `premature_abandonment` `1.00`, `valid_reasoning` `0.86`, `arithmetic_slip` `0.85`, `setup_misread` `0.85`, `format_box_failure` `0.66`).
  - Exported strictly clean blinded human-validation packet `artifacts/mechanistic_audit/human_check_30.jsonl` (`30` items, SHA-256 `00ebb26c...`, zero model names or LLM labels). Not scaled pending owner human check (`N=30`).

### 3. Expanded Trusted `BasetenSandbox` Dispatcher & Post-Freeze Own-Model Recovery Spec (`$0.00` CPU)
- Expanded `_BASETEN_FIXED_RUNNER` in `scripts/edgethink/verified_solver.py` (strictly zero arbitrary model Python given verified `network_isolated: false`) with schema-validated pure-stdlib `verify_substitution`, `number_theory`, `combinatorics`, `poly_calculus`, and expanded STEM `unit_conversion` (9 total allowlisted tools); verified **`8/8`** tests in `tests/edgethink/test_verified_solver.py` including isolated `-I` subprocess execution and injection refusals.
- Authored `docs/POST_FREEZE_OWN_MODEL_RECOVERY_SPEC.md` and `configs/edgethink/post_freeze_recovery_spec.json` defining two clean own-model recovery levels (`EdgeThink Core` 100% own-model vs `EdgeThink Verified` + blind deterministic `BasetenSandbox`, zero test-time cloud LLM calls) across `Fast`/`Balanced`/`Deep` modes, separate `72`-item fresh calibration (`K=1/2/3/5` + conditional diversity check) vs untouched `240`-root + `60`-perturbation (`300`-item) deterministic final generalization suite across fair matched baselines (`BF16`, `Google W4 QAT`, `H3-QAT-4`, `W4-4`), and measured-rate Plan A (`$3.13` free HF dev) / staged Plan B (`$13.75` exp / `$18.94` caps -> recommended `$15–$18` optional personal HF top-up only after B1 gate, finishing by Friday evening).

### 4. Reconciled Settled Balances & Repository Compliance
- **Balances:** HF dev **`~$3.31`**; Modal dev **`~$8.78`**; Baseten Model APIs **`~$98.48`** (`$99.40 - $0.9221`); Baseten Sandboxes **`~$100.00`** (`$0.00` spent this turn); Protected Reserves **`$20` HF / `$30` Modal** untouched; Final-Val Reserves **`$16` HF / `$9` Modal** untouched; Personal Funds **`$30.00`** untouched (`$0.00` spent).
- **Verification:** `gate12_probe.py check-env` **13 passed, 1 expected Windows-local fail (`whitehalo_1_3_0`), 0 warnings, 1 skipped (`gpu`)**; YAML schema parity `0` missing / `0` extra keys vs `halo/competition`.


---

## 2026-12-09 (Post-Freeze Plan B Infrastructure Implementation, Release Runbook Repair & Controlled Pilot-200 Analysis)

*Authorized spend this turn: **`$0.00` across all providers** (HF, Modal, Baseten APIs, Baseten Sandboxes, personal). Zero GPU jobs, zero Baseten calls, zero sealed `reference/` access, zero public publishing, `final_review: false`, strictly pinned on Halo 1.3.0 / `base_commit e4048dd7cbbfbc71dacf58281fa0f9063675af9f` and frozen `H3-QAT-4` (`83f8829e...`).*

### 1. Mandatory Sealed Eval, Release Runbook & Lineage Corrections (`$0.00`)
- Implemented `scripts/edgethink/sealed_eval_runner.py` + `tests/edgethink/test_sealed_eval_runner.py` (5/5 passed): single-server-per-arm native Halo vLLM 0.32.0 runner for all 4 arms (`h3_qat_4`, `stock_bf16`, `google_w4_qat`, `trained_w4_4`) across `MATH-500` (500) + `AIME 2024–2026` (90) × 3 seeds (`1,770` completions/arm), locked SymPy strict + relaxed scoring, full completion preservation, SHA-256 verification (incl. `W4-4` bucket master `acb4226f...` overlay+repack -> `370075de...`), and `$16.00` HF final-val reserve reconciliation (`$8.33` expected / `$12.94` conservative / `$15.13` 4-arm hard cap; flagged `$0.87` tight retry margin -> sequential launch order + `$9.00` Modal fallback).
- Upgraded `scripts/edgethink/reproduce_eval.py` (`--max-num-batched-tokens 16384`, `--anonymous` `token=False` + cleared HF env tokens, strict + relaxed scoring, explicit gating error vs anonymous reproduction distinction).
- Repaired full inherited lineage everywhere (`Stock BF16 → conv_w4_23 [350 steps] → Wave C PTQ H3-Affine-4 [172 cal rows] → Wave D H3-QAT-4 [250 steps]`; 600 cumulative gradient steps), corrected false `+10.0 pp over H3-Affine-4` claim to verified 3-seed Frozen 710 `+2.22 pp [-1.78, +6.22]` strict (`p_holm = 1.0`) / `+2.00 pp` relaxed, corrected `shortest_natural_sft` generator provenance (`3,193` non-math + `137` test from stock BF16; `1,419` math train from `Pilot B1 step 600`), fixed non-existent `evaluation/math_grader.py` reference, and verified `competition/submission.yaml` exact key parity (`0` diff, `final_review: false`).

### 2. Trajectory Safety & Scrubbing Tool (`$0.00`)
- Implemented `scripts/edgethink/prepare_trajectories.py` + `tests/edgethink/test_prepare_trajectories.py` (3/3 passed): submission-only Claude Code + Antigravity session filtering, multi-pass secret/PII/private-infra/sealed redaction, anti-git-staging guard, `inclusion_exclusion_manifest.json`, `redaction_summary.json`, pinned Docker `trufflesecurity/trufflehog:3.88.25` `:ro` mount command, compression/checksum, and mandatory owner manual review gate.

### 3. Blinded Human Review Tool, `--score-human-check` & Controlled Pilot-200 Analysis (`$0.00`)
- Implemented `scripts/edgethink/human_check_review.py` (strictly blinded CLI + localhost web UI, save/resume, tamper-evident `--lock` before auditor reveal) and added `--score-human-check` to `scripts/edgethink/mechanistic_error_audit.py` (Human vs Flash `N=30`, Human vs Pro ITT `N=30` & parsed `N=27`, class-specific κ/F1, confusion matrices, uncertainty breakdown).
- Implemented and executed `scripts/edgethink/pilot200_controlled_analysis.py` (`logs/mechanistic_audit/pilot200_controlled_analysis.json`, updated `docs/MECHANISTIC_AUDIT_PILOT_200_REPORT.md`): verified `200/200` SHA-256, `30/30` Pro overlap (`27` parsed, `3` Pro truncations, `3` zero-support classes), corrected the suite-mixing first-error timing confound (`dev_math` matched `H3-QAT-4` med `3,556` tok / `0.77` frac vs `Stock BF16` `4,335` / `0.86`; paired `Δfrac = +0.07`), documented 16k audit-truncation distortion (up to `3,604` tok) and `30/99` post-`<channel|>` late quote bias, built prefix censoring tables (`512/1024/2048/3072`), and categorized all `30` + `27` discordant strict-vs-validity items as requiring human adjudication.

### 4. Independent Cal-72 / Final-300 Suite & Live EdgeThink Core/Verified Runner (`$0.00`)
- Implemented `scripts/edgethink/edgethink_eval_suite.py` + `tests/edgethink/test_edgethink_eval_suite.py` (5/5 passed): strictly disjoint `Cal-72` (`25` families, `72` roots) and `Final-300` (`38` families, `240` roots + `60` linked robustness variants), dual-verified solvers + witness-checked IF/tool graders, strict verifier blindness & leakage tests, `0` hits across all 5 non-sealed contamination levels, Cal-72 generated untracked (`full_sha256 76d7a263...`, `blind_sha256 b7dfaa3e...`), generator/grader hashes frozen in `configs/edgethink/edgethink_eval_freeze.json` (`edgethink_eval_suite.py` SHA-256 `162f16f4...`), and Final-300 kept owner-isolated outside repo.
- Implemented `scripts/edgethink/edgethink_live_runner.py` (real two-stage `P=3072` cancellation vs KV-reusing continuation, `Core` vs `Verified` across `Fast`/`Balanced`/`Deep`, 1-retry prompt-visible IF/tool repair, 9-tool blind dispatcher integration, own-model self-critique, `matched_random`/`uniform_k` ablations, per-model policy fit, full token/cost/latency/VRAM telemetry) and `scripts/edgethink/plan_b_bundles.py` (multi-signal B1b trigger replacing rigid 2 pp rule, B2 preservation on B1 failure with minimal personal funding, exact B0+B1 `$2.84 <= $3.31` dry-run verification) + `tests/edgethink/test_edgethink_live_runner.py` (4/4 passed).
- **Verification:** `pytest` **36 passed, 0 failed** (`32.86s`); `gate12_probe.py check-env` **13 passed, 1 expected Windows-local fail (`whitehalo_1_3_0`), 0 warnings, 1 skipped (`gpu`)**; zero new env-var or `sys.path` convention violations.

### 5. Production Readiness Hardening — Batched Concurrency, 9-Tool Blind Coverage, Multi-Model Campaign Driver, 4-Arm Holm Aggregator, Rights-Aware Dataset Bundler & External Trajectory Audit (`$0.00` CPU)
- **Live Runner Concurrency & 9-Tool Blind Coverage (`scripts/edgethink/edgethink_live_runner.py`):** Added `run_batch_mode` (`--concurrency 16`, `_ThreadSafeToolExecutor` lock serializing single-session `BasetenBoundedToolExecutor`, incremental JSONL flush + `--resume`), `PeakVramMonitor` (`nvidia-smi` background poller, graceful `None` on CPU hosts) + `constrained_memory_eval.parse_vllm_memory_log`, fixed relative tolerance (`0.015 <= 1.0`) in `verify_substitution` (preventing Ideal Gas Law validation errors), and expanded prompt-only blind extractors across ALL **9/9 allowlisted tools** (`32/44 = 72.7%` Cal-72 reasoning coverage, `200/240 = 83.3%` disposable Final-300 reasoning coverage, `0` gold rejections, `0` un-falsified wrong perturbations).
- **Multi-Model Plan B Campaign Orchestrator (`scripts/edgethink/plan_b_campaign.py`, `scripts/edgethink/plan_b_bundles.py`):** Built executable multi-model stage runner for B1 (3 models, single vLLM server/model, nested `K=5` + live `P=3072` + per-model `ControllerPolicy` freeze + multi-signal B1b trigger), B1b (`build_b1b_altmethod_prompts` generating `44 × 2 = 88` blind alt-method prompts), B2 (4 models incl. `W4-4` bucket master repack, saving reusable K=1 pools), B3 (3 isolated per-model jobs `50m/$2.30`, `55m/$2.55`, `71m/$3.25` = `$8.10` cap enforcing frozen policy SHA-256 + B2 K=1 reuse), and B4 (`W4-4` adaptive + `h3_qat_4` `0.125` allocator-proxy 12 GiB telemetry).
- **4-Arm Sealed-Eval Aggregator (`scripts/edgethink/sealed_eval_runner.py`):** Added `--aggregate-dir` verifying `completions.jsonl` SHA-256 & `digest_verification`, computing paired prompt-clustered bootstrap CIs (`10,000` resamples) with **Holm-Bonferroni step-down multiplicity correction**, Markdown summary table, and exact paste-ready `competition/submission.yaml` Section 3 (`result:`) YAML snippet.
- **Rights-Aware Dataset Release & Pointer Bundler (`scripts/edgethink/build_dataset_release_bundle.py`, `tests/edgethink/test_dataset_release_bundle.py`):** Confirmed `artifacts/wave_g2/validation_160_v2.jsonl` `openr1_math` rows contain scraped NuminaMath `reference_solution` text (`© John Scholes`). Built bundler that **unconditionally strips `reference_solution` in ALL modes**, defaults to `--mode pointer` (hash-verified reconstruction pointers for DeepScaleR & OpenR1/NuminaMath-1.5; direct text for permissive Tulu-3 ODC-By, Hermes Apache-2.0, UltraChat MIT, Nemotron-Science-v1 CC BY 4.0, original Cal-72 & `style_controlled_math_60`), refuses `reference/` and `Final-300` paths, and verifies exact per-row `prompt_sha256` on reconstruction.
- **Local External Trajectory Scrubber Run & Audit (`scripts/edgethink/prepare_trajectories.py`):** Executed strictly outside git (`../edgethink_trajectories_sanitized_staging`, zero uploads): discovered **`36`** sessions, included **`21`** submission sessions (`133.33 MB` raw -> `136.04 MB` sanitized, max single file `83.08 MB` -> confirms public HF hosting required), excluded **`15`** unrelated sessions (`229.35 MB`), applied **`55,351` redactions** (`secrets: 9`, `pii: 52,769`, `private_infra: 2,535`, `sealed_guard: 38`). Added fast lowercase substring pre-filters in `redact_text` and updated tar/trufflehog commands to target `trajectories/` only; fixed absolute local path link in `docs/PUBLIC_RELEASE_READINESS_AND_CARDS.md`.
- **End-to-End Mock-vLLM Integration & Final Checks (`tests/edgethink/test_plan_b_end_to_end.py`):** Real localhost `ThreadingHTTPServer` `/v1/completions` test at `concurrency=4` verified frozen wire payloads, live two-stage `P=3072` abort + continuation, `--resume` skipping 100% of completed HTTP calls, B2->B3 K=1 reuse, frozen policy SHA tamper refusal, blind 9-tool rescue, and root-vs-variant family-clustered bootstrap. All **40/40** EdgeThink tests pass, `check_links.py` passes with `0` errors on `competition/SUBMISSION.md` and `docs/PUBLIC_RELEASE_READINESS_AND_CARDS.md`, `competition/submission.yaml` has `0` key diffs (`final_review: false`), and `gate12_probe.py check-env` matches the expected Windows-local profile.

### 6. Live-Signature Bug Fixes, Offline Plan B Scorer, External Dataset Pointer Build & Zero-Residual Trajectory Scrubber Audit (`$0.00` CPU)
- **Thursday AM W4-4 Repack & `reproduce_eval.py` Bug Fixes (`scripts/edgethink/sealed_eval_runner.py`, `scripts/edgethink/reproduce_eval.py`):** Audited live signatures and caught two guaranteed runtime failures before GPU launch: fixed `stage_w4_4_packed_checkpoint` to call `conventional_w4_23.overlay_source(train_dir, work_dir)` (positional 2-arg signature) and `deploy_bench_22f.py pack --config conv_w4_marlin_ple_int4 --source ... --out-dir ... --out ...` (both `--out-dir` and `--out` JSON), verifying `served_decoder_linear_sha256` (`ef0cd7f8...`) + `model.safetensors` SHA-256 (`370075de...`) and deleting the ~16 GB temporary BF16 overlay before serving; upgraded `reproduce_eval.py` to pass `tolerance` into `wave_g_verify` and fail loud with actionable guidance on unreconstructed pointer JSONLs.
- **Offline Plan B Gate & Final-300 Pareto Report Builder (`scripts/edgethink/plan_b_report.py`, `tests/edgethink/test_plan_b_report.py`):** Added `score-b1` (automated B1 gate + multi-signal B1b trigger + frozen policy SHA manifest) and `score-final` (offline owner-isolated Final-300 scorer enforcing B1→B3 policy SHA parity, zero double-counting reuse audit, primary-root vs linked-variant separation with paired perturbation consistency, family-clustered paired bootstrap with Holm-Bonferroni correction, and Markdown Pareto tables).
- **Zero-Bucket Anonymous B0 Launch Emitter (`scripts/edgethink/plan_b_bundles.py`):** Separated Stage B0 (`build_b0_anonymous_hf_command`) from private-bucket `hf_jobs_bundle` jobs so B0 mounts zero private buckets, passes zero `--secrets`, and defaults to 100% Apache-2.0 `eval/style_controlled_math_60.jsonl` (working seamlessly under `--mode pointer`).
- **Real External Pointer Dataset Build & Zero-Residual Trajectory Idempotency Audit:** Built `../edgethink_public_dataset_stage` (`--mode pointer`, strictly outside git, zero upload): verified `100%` `SHA256SUMS` across `shortest_natural_sft/{train,test}.jsonl` (`4,612` / `137` rows), `dev_math.jsonl` (`150`), `eval_80_tasks.jsonl` (`80`), `validation_160_v2.jsonl` (`160` rows, `160` `reference_solution` keys stripped, `0` `John Scholes` leaks, `80/80` OpenR1 pointers), `style_controlled_math_60.jsonl` (`60`), and `cal72_dev.jsonl` (`72`). Fixed JSON dictionary-key redaction, line-bounded `phone_context`, and strictly idempotent `url_embedded_creds` in `prepare_trajectories.py`, catching `2,172` additional dictionary-key PII/secret/infra matches (`57,523` total redactions in `78.48s` across `21` included sessions, `133.65 MB` -> `136.30 MB`) with **`0` residual hits (`{}`) on full 2nd-pass JSON idempotency check**.
- **Verification:** **`43 passed, 0 failed`** (`28.32s`) across 11 EdgeThink test modules; `check_links.py` `0` errors; `gate12_probe.py check-env` **13 passed, 1 expected Windows-local fail (`whitehalo_1_3_0`), 0 warnings, 1 skipped (`gpu`)**; zero uncatalogued env vars or PII/secrets in changed files.


---

## 2026-12-10 (Mandatory 4-Model Sealed Eval Preflight, Initial Launch Attempt & Immediate Root-Cause Fix — No Auto-Retry)

*Authorized spend this turn: **`~$0.023` HF final-validation reserve** (of `$16.00` cap; `$15.977` remaining), **`$0.00` HF dev**, **`$0.00` Modal**, **`$0.00` Baseten APIs**, **`$0.00` Baseten Sandboxes**, **`$0.00` personal**. Zero local `reference/` access, zero sealed disclosure, zero public publishing, `final_review: false`, strictly pinned Halo 1.3.0 / `base_commit e4048dd7...` and frozen `H3-QAT-4` (`83f8829e...`).*

### 1. Live Preflight & Runner Hardening (Commit `5957b1a1`)
- Audited private HF storage (`87.036 GB` total: bucket `69.196 GB` `private: true` + 3 private repos `17.840 GB`; `< 95.0 GB` guard with `~7.96 GB` headroom), verified all 4 model repos/revisions/bytes/SHA-256s live (fixed `stock_bf16` byte size `15,882,477,500` -> `15,992,595,884`), and verified all 4 public ungated sealed dataset repos via Hub metadata API (`MATH-500@6e4ed1a2`, `aime_2024@2fe88a2f`, `aime_2025@c94da77e`, `aime_2026@d61f4868`; zero rows read locally).
- Hardened `scripts/edgethink/sealed_eval_runner.py`: moved `trained_w4_4` ephemeral local-disk overlay/repack strictly outside `work_arm_dir` (`tempfile.gettempdir()`) with `finally:` cleanup so `0` B of 4th packed weights copy to HF bucket; added `--publish-dir` copying only `completions.jsonl`, `summary.json`, `vllm_<arm>.log`, `sealed_eval_summary.json` into durable private bucket `/outputs/sealed_eval_final_20261210/<arm>`; sanitized per-item error handler (`request_error_type` only); fixed exact `hf jobs run` CLI flags (`--detach`, `--attempts 1`, `-v`, `-e`, `--secrets HF_TOKEN`, `--`); passed live `hf jobs run --dry-run` on all 4 arms (`rc=0`).
- Uploaded clean audited `git archive HEAD` (`27.44 MB`, `0` top-level `reference/` entries) to `hf://buckets/johannn05/edgethink-runs/sealed_eval_final_20261210/_inputs/edgethink_checkout.tar.gz`.

### 2. Initial 4-Arm Launch Attempt (`30s` Combined Running = `~$0.023`), Root-Cause Fix & Strict No-Auto-Retry Hold
- Submitted all 4 standalone sealed `rtx-pro-6000` jobs (`--detach --attempts 1`, enforced caps `$3.44 + $4.35 + $3.90 + $3.44 = $15.13 <= $16.00`):
  - `h3_qat_4`: `6b1a05d327757469b97121bf` (`ERROR` at `8s`, `~$0.0061`)
  - `stock_bf16`: `6b1a05d627757469b97121c9` (`ERROR` at `7s`, `~$0.0053`)
  - `google_w4_qat`: `6b1a05d827757469b97121ce` (`ERROR` at `7s`, `~$0.0053`)
  - `trained_w4_4`: `6b1a05db521aa6716e05b200` (`ERROR` at `8s`, `~$0.0061`)
- **Operational diagnosis (zero sealed content exposed):** Inside the live `vllm-0.32.0-1.3.0` container, checkout extraction, locked SymPy grader check, Hub download, raw file SHA-256 verification on all 4 sealed files (`MATH-500` + `AIME 2024–2026`), parquet parsing, and `MATH-500` `prompt_set_sha256` (`d7bd0d3f...`) ALL passed. Exit occurred at `load_sealed_suites` line 502 because `_normalize_row` stripped leading/trailing whitespace before hashing `AIME-2024-2026` `prompt_set_sha256`, whereas `scripts/edgethink/build_dataset_splits.py:143` hashed raw `str(row["problem"])` without `.strip()`.
- **Fix verified & staged (ZERO automatic retry per owner directive):** Updated `_normalize_row` / `load_sealed_suites` in `scripts/edgethink/sealed_eval_runner.py` to preserve `_raw_problem` for `prompt_set_sha256` parity while keeping `.strip()` for prompt rendering; added regression unit test (`10/10` passed in `tests/edgethink/test_sealed_eval_runner.py`); rebuilt and replaced `edgethink_checkout.tar.gz` in private bucket; held relaunch pending explicit owner authorization (`$15.13 + ~$0.023 = ~$15.15 <= $16.00` reserve, `$0.85` cap headroom).

### 3. Owner-Authorized 4-Arm Relaunch & Live vLLM Inference Verification (Commit `7be5ba15`, Archive `a3f6493a...`)
- Relaunched all four standalone sealed HF `rtx-pro-6000` jobs (`--detach --attempts 1`, enforced caps `$3.44 + $4.35 + $3.90 + $3.44 = $15.13 <= ~$15.98` remaining HF final-validation reserve) with execution-time `sha256sum -c -` verification of `/outputs/sealed_eval_final_20261210/_inputs/edgethink_checkout.tar.gz` (`a3f6493a16b6261da92e931c1af678076fa4126a43a93205b299fce938405a90`).
- **Live verified at `~7m` runtime (`4/4` archive `OK`, `4/4` AIME+MATH-500 hashes passed, `4/4` checkpoint SHA-256s + `trained_w4_4` ephemeral `/tmp` overlay/repack passed, `4/4` vLLM loaded and generating with `0` errors):**
  - `h3_qat_4` (`6b1a08dc27757469b97129a0`, `75m` / `$3.44` cap): `RUNNING` `411s`, `done=400/1770`, `780,615` tok, `4,870 tok/s`, `errors=0`
  - `stock_bf16` (`6b1a08df27757469b97129a5`, `95m` / `$4.35` cap): `RUNNING` `409s`, `done=400/1770`, `712,139` tok, `3,875 tok/s`, `errors=0`
  - `google_w4_qat` (`6b1a08e2521aa6716e05ba81`, `85m` / `$3.90` cap): `RUNNING` `406s`, `done=400/1770`, `772,920` tok, `4,118 tok/s`, `errors=0`
  - `trained_w4_4` (`6b1a08e427757469b97129ad`, `75m` / `$3.44` cap): `RUNNING` `403s`, `done=200/1770`, `332,731` tok, `3,624 tok/s`, `errors=0`
- Durable private bucket output target: `hf://buckets/johannn05/edgethink-runs/sealed_eval_final_20261210/{h3_qat_4,stock_bf16,google_w4_qat,trained_w4_4}/` (`private: true`, zero raw sealed disclosure).

### 4. B1 Live Calibration Completion (`Cal-72`, Strictly Blind to Sealed) & Policy Lock (`6b1a0cb327757469b97134f4`)
- **Execution (`1822a70a`, `rtx-pro-6000`, `--attempts 1`, `46m` cap `$2.11 <= $2.15`, Baseten Sandbox cap `$0.15`):** `COMPLETED` in **`2,175s` (`36.2m`)**, settled estimate **`$1.6615` HF dev** (`~$1.65` free HF dev remaining, preserving `$0.69` B0 allocation with `~$0.96` headroom) + **`$0.0178` Baseten Sandbox** (`3` sessions closed between models, **`493/493 = 100%`** live deterministic tool calls, `0` budget violations, `0` security violations, `network_isolated: false` disclosed). Zero Modal, Baseten Model API, or personal spending.
- **Inputs Verified at Execution (`3/3 OK`):** `edgethink_checkout.tar.gz` (`a587b0dd...`, `0` `reference/` entries), `cal72_inference_blind.jsonl` (`b7dfaa3e...`, `72/72` blind), `cal72_dev.jsonl` (`76d7a263...`).
- **Locked Per-Model Policies (Frozen Strictly on `Cal-72` BEFORE Examining Sealed Accuracy Outcomes, `..\edgethink_plan_b_outputs\b1_gate_decision.json`):**
  - `h3_qat_4`: `policy_sha256=f293cd5f8aa0dee392370e3c582087f636812c7cb5252fe70498ab191e5eaaf0` (`selector=majority`, `abort_thr=0.35`, `P=3072`)
  - `google_w4_qat`: `policy_sha256=fcb7b2bf211caada6f30f77e26f3905572ea007eb228066ce6022825b242379d` (`selector=confidence_weighted`, `abort_thr=0.35`, `P=3072`)
  - `stock_bf16`: `policy_sha256=7458701c3d965f227bd3fa18963284d4474b489428f24d5d68cfb33ddf700ea3` (`selector=majority`, `abort_thr=0.35`, `P=3072`)
- **Live Cal-72 Results (`72` items: `24` math, `20` STEM, `14` IFEval, `14` tool):**
  - `h3_qat_4`: `fast_standalone` **`73.61%`** (math `66.7%`, STEM `75.0%`, IF `71.4%`, tool `85.7%`, `112.0k` tok) → `fast_core` **`76.39%`** (`+2` net, `0` reg) → `fast_verified` **`79.17%`** (`+4` net, `0` reg, `31/31` sandbox, STEM `85.0%`) → `balanced_core` **`81.94%`** (`+6` net, `1` reg, `1` abort/`7` cont) → `balanced_verified` **`80.56%`** (`0` vcalls due to disagreement-only gate) → `matched_random` **`86.11%`** (`+9` net, `173.0k` tok) → `uniform_k3` `79.17%` → `deep_core` `80.56%` (`23` critiques) → `deep_verified` **`86.11%`** (`+9` net, **`+5.55 pp` over `deep_core` purely from blind Baseten Sandbox verification**, STEM `90.0%`, `157/157` sandbox, `20` critiques). Nested reasoning `pass@1/2/3/5`: `31/44 (70.5%) -> 81.3% -> 39/44 (88.6%) -> 40/44 (90.9%)`; `B1b` trigger `False` (`oracle_headroom=4/44 = 9.09 pp`, `2.77` distinct answers/failed item -> bottleneck is selection/verification, not diversity).
  - `google_w4_qat`: `fast_standalone` `66.67%` (rel `76.39%`) → `fast_core` `72.22%` → `fast_verified` `72.22%` (`24/24` sandbox) → `balanced_core` `76.39%` → `balanced_verified` `77.78%` (`2/2` sandbox) → `matched_random` `72.22%` → `uniform_k3` `79.17%` → `deep_core` `81.94%` → `deep_verified` `81.94%` (`128/128` sandbox). `B1b` trigger `False`.
  - `stock_bf16`: `fast_standalone` `75.00%` (rel `80.56%`) → `fast_core` `79.17%` → `fast_verified` `79.17%` (`28/28` sandbox) → `balanced_core` `84.72%` → `balanced_verified` `84.72%` → `matched_random` `86.11%` → `uniform_k3` `86.11%` → `deep_core` `87.50%` → `deep_verified` `87.50%` (`123/123` sandbox). `B1b` trigger `True` (only on stock BF16).
- **Automated B1 Advancement Gate (`advance_to_b3_b4_eligible=False`, `b2_preserved_regardless=True`):** Passed `zero_sandbox_security_violations`, `verifier_exec_health_ok` (`100%`), `positive_adaptive_or_verifier_signal`; **failed** `beats_or_matches_random_allocation` (`h3_qat_4` `balanced_core` `81.94%` trailed `matched_random` `86.11%` by `-3` items, and `balanced_verified` fired `0` sandbox calls under disagreement-only gating) and `live_cancellation_overhead_ok` (`13.34%` billed Stage-1b continuation prefill token share vs `<10%` threshold). `B2` standalone Final-300 generalization remains preserved regardless.

### 5. Complete 4-Model Standalone Sealed Validation Results (`7,080/7,080` Verified Outside Git, `$3.55` Settled)
- **Completion & Verification (`..\edgethink_sealed_eval_final\aggregated_4arm_report.json`; raw completions kept strictly outside git, never printed or published):**
  - `h3_qat_4` (`6b1a08dc27757469b97129a0`): `COMPLETED` `1,071s` (`$0.8181`), `1,770/1,770`, `req_errors=0`, `digest_ok=True`, `comp_sha=2a265e13301e895c...`
  - `stock_bf16` (`6b1a08df27757469b97129a5`): `COMPLETED` `1,210s` (`$0.9243`), `1,770/1,770`, `req_errors=0`, `digest_ok=True`, `comp_sha=693aa5f9f4a71cd2...`
  - `google_w4_qat` (`6b1a08e2521aa6716e05ba81`): `COMPLETED` `1,204s` (`$0.9197`), `1,770/1,770`, `req_errors=0`, `digest_ok=True`, `comp_sha=943c90cd574fe6a0...`
  - `trained_w4_4` (`6b1a08e427757469b97129ad`): `COMPLETED` `1,163s` (`$0.8884`), `1,770/1,770`, `req_errors=0`, `digest_ok=True`, `comp_sha=ce9043f43fb39d6a...`
  - All 4 sealed dataset raw SHA-256s + `MATH-500` & `AIME-2024-2026` `prompt_set_sha256` verified `True`.
- **Headline Aggregate Metrics (`MATH-500` `500×3` + `AIME 2024–2026` `90×3`, `max_tokens=6144`):**
  - `h3_qat_4` (`5.97 GiB`): Overall-590 **`70.45%`** strict (`±0.64pp` seed std) / **`72.15%`** relaxed | MATH-500 **`78.27%`** strict / **`80.27%`** relaxed | AIME 24–26 `27.04%` strict / `27.04%` relaxed (`2024`: `31.11%`, `2025`: `23.33%`, `2026`: `26.67%`) | `valid_fmt=86.44%`, `trunc=12.54%` (AIME `40.00%`), `mean_tok=2,572.6`, `tok/corr=3,651.6`.
  - `stock_bf16` (`16.0 GB`): Overall-590 `61.13%` strict (`±0.90pp`) / `68.31%` relaxed | MATH-500 `66.53%` strict / `73.60%` relaxed | AIME 24–26 **`31.11%`** strict / **`38.89%`** relaxed (`2024`: `38.89%`, `2025`: `21.11%`, `2026`: `33.33%`) | `valid_fmt=71.07%`, `trunc=9.32%` (AIME `30.74%`), `mean_tok=2,391.2`, `tok/corr=3,911.6`.
  - `google_w4_qat` (`11.5 GB`): Overall-590 `46.67%` strict (`±1.75pp`) / `69.83%` relaxed | MATH-500 `52.60%` strict / `76.07%` relaxed | AIME 24–26 `13.70%` strict / `35.19%` relaxed (`2024`: `15.56%`, `2025`: `11.11%`, `2026`: `14.44%`) | `valid_fmt=54.80%`, `trunc=12.26%`, `mean_tok=2,604.0`, `tok/corr=5,579.9`.
  - `trained_w4_4` (`6.10 GB`): Overall-590 `71.13%` strict (`±0.29pp`) / `73.45%` relaxed | MATH-500 `79.00%` strict / `81.40%` relaxed | AIME 24–26 `27.41%` strict / `29.26%` relaxed (`2024`: `32.22%`, `2025`: `21.11%`, `2026`: `28.89%`) | `valid_fmt=85.82%`, `trunc=12.65%`, `mean_tok=2,549.9`, `tok/corr=3,584.8`.
- **Paired Prompt-Clustered Bootstrap Contrasts (`10,000` Resamples, Holm-Bonferroni Adjusted):**
  - `h3_qat_4 vs stock_bf16`: Overall-590 **`+9.32 pp [+6.84, +11.81]`** strict (`p_holm=0.00000`) / **`+3.84 pp [+1.30, +6.38]`** relaxed (`p_holm=0.01300`); MATH-500 **`+11.73 pp`** strict (`p_holm=0.00000`) / **`+6.67 pp`** relaxed (`p_holm=0.00000`); AIME 24–26 `-4.07 pp [-10.00, +1.48]` strict (`p_holm=0.72000`, n.s.) / **`-11.85 pp [-17.78, -6.30]`** relaxed (`p_holm=0.00000`, honest hard-AIME truncation/relaxed tradeoff).
  - `h3_qat_4 vs google_w4_qat`: Overall-590 **`+23.79 pp [+20.96, +26.55]`** strict (`p_holm=0.00000`) / `+2.32 pp [+0.34, +4.35]` relaxed (`p_holm=0.09280`, showing ~21.5 pp of strict gap is format compliance); MATH-500 **`+25.67 pp`** strict / **`+4.20 pp`** relaxed (`p_holm=0.00000`); AIME 24–26 `+13.33 pp` strict (`p_holm=0.00200`) / `-8.15 pp` relaxed (`p_holm=0.00360`).
  - `h3_qat_4 vs trained_w4_4`: Statistically indistinguishable across all suites (`-0.68 pp` overall strict `p_holm=1.00`, `-1.30 pp` overall relaxed `p_holm=0.3498`, `-0.73 pp` MATH-500 strict `p_holm=1.00`, `-0.37 pp` AIME strict `p_holm=1.00`).
- **Final-Validation Reserve Reconciliation (NOT Reallocated):** Settled HF final-validation spend = `$3.5506` + `$0.023` initial 8s attempt = **`~$3.57` / `$16.00`** → **`~$12.43` unused** (kept strictly ring-fenced; zero automatic reallocation).

### 6. `$0.00` CPU Forensic B1 Diagnosis, Tightened B1-R Screening Pilot (`<= $1.50`, `24–36` Items), Conditional `$12.43` Release Gate & Procedure-Derived Bootstrap P-Value Resolution (`docs/B1R_ENGINEERING_DIAGNOSIS_AND_PLAN.md`)
*Actual expenditure this turn: **`$0.00` across all providers** (CPU-only; zero GPU jobs, zero Baseten calls, zero personal funds spent, zero raw sealed `reference/` or sealed completion access, `final_review: false`, original failed B1 gate & policy SHA-256 hashes preserved verbatim).*

- **Identical-Pool B1 Forensic Diagnosis (`scripts/edgethink/b1_forensic_audit.py`, `logs/plan_b/b1_forensic_diagnosis.json`):**
  - *Hypothesis A ("self-critique-induced regression"):* **Diagnosed as implementation bugs, not critique choosing wrong answers.** `119/119 (100.0%)` self-critique calls across all 3 models (`23+20` `h3_qat_4`, `21+19` `google_w4_qat`, `18+18` `stock_bf16`) truncated at `max_tokens=1024` returning `critique_extracted=None` (`121,856` billed tokens, `0` answers extracted). Apparent regression vs `policy.selector` (`-2` `h3_qat_4 deep_core`, `-1` `h3_qat_4 deep_verified`, `-1` `google_w4_qat deep_core/deep_verified`) was **100% caused by hardcoded `strategy="shortest_valid"` fallback** overriding `policy.selector` on identical K=5 pools (`h3_qat_4` identical K=5 `majority`: `36/44` unverified, `39/44` verified = `63/72` tying `stock_bf16`). In addition, `_keys_equivalent` stripped `/` from SymPy rational STEM keys (`"3653/100" -> 3653100`), causing `20 -> 5` (`h3_qat_4`), `19 -> 6` (`google_w4_qat`), and `18 -> 3` (`stock_bf16`) unnecessary `deep_verified` critique triggers.
  - *Hypothesis B ("zero-call `balanced_verified` & `-1` item"):* **Diagnosed as three coupled bugs:** (1) `balanced_verified` re-generated fresh live `temp=1.0` `c0`s instead of reusing `balanced_core`'s `c0` (`2/44` identical on `h3_qat_4`, `5` sampling-variance flips with `0` sandbox calls); (2) `escalate_to_k2_on_long_or_unboxed` was dead code (`37/44` `h3_qat_4` stayed at `K=1`), while disagreement-only gating skipped verifying `5/7` verifiable clean-wrong `c0`s; (3) `matched_random` added hardcoded `20%` K2 escalation on unshared `c0`s (`+9.2%` to `+29.2%` more generated tokens). On the identical archived B1 K=5 pool, `AdapVer` (`verify_c0_and_active`) lifts `h3_qat_4` `33/44 -> 37/44` (`+4` items = `+9.09 pp`, `39` sandbox calls).
  - *Two-stage & verifier tolerance:* vLLM prefix caching WAS active (`59.9%` peak hit rate on `h3_qat_4`), while `5/7` continued `h3_qat_4` items ran to `6,144` truncation (`0/5` correct); tightening `verify_substitution` to `0.01` + linear calorimetry residual eliminates tolerance mismatch (`5` `confirmed_but_wrong` + `1` `falsified_but_right` on `h3_qat_4`).
- **Engineering Hardening & Tightened B1-R Screening Pilot (`edgethink_live_runner.py`, `plan_b_campaign.py`, `plan_b_bundles.py`, `plan_b_report.py`, `configs/edgethink/post_freeze_recovery_spec.json`):**
  - Preserved original failed B1 gate (`6b1a0cb327757469b97134f4`), all negative results, and exact legacy SHA-256 compatibility for all 3 original B1 policy hashes (`f293cd5f...`, `fcb7b2bf...`, `7458701c...`).
  - Implemented Stage **`B1R`** in isolated namespace `plan_b_20261210/b1r`: **tightened `$1.50` HF cap** (`32m`, `$1.47` worst case / `~$1.05` expected, `$0.10` Baseten Sandbox cap), strictly enforced **`24–36`-item** stratified scope (generated untracked `artifacts/edgethink_eval/cal36_b1r_dev.jsonl` SHA-256 `856adcf2...38e2` & `cal36_b1r_inference_blind.jsonl` SHA-256 `b1dc74d9...769`: `12` math, `10` STEM, `7` IF, `7` tool across all `25/25` Cal-72 families), explicitly tagged as **engineering/policy-screening pilot (NOT definitive statistical validation; independent untouched Final-300 preserved as primary confirmation)**.
  - Implemented exact `balanced_core -> balanced_verified` `c0` sharing (`reuse_two_stage_c0=True`), `verify_c0_and_active` selective gating, identical-pool `deep_core_no_critique` / `deep_verified_no_critique` baselines, `policy.selector` critique fallback (`max_tokens=2048` + auto-disable if critique fails screening), empirical-rate `matched_random`, STEM fraction equivalence fix, and `0.01` linear calorimetry verifier fix.
- **Fail-Closed Conditional Release Gate for Unused `$12.43` Internal HF Final-Validation Allocation (`plan_b_bundles.evaluate_conditional_final_val_release`):** Held (`release_approved: false`, `$0.00` released, `personal_funds_auto_spend_allowed: false`) until B0 anonymous public reproduction, all mandatory validation obligations, live HF billing dashboard reconciliation, and explicit owner release authorization all clear. Once conditionally released post-B0, `$0.96–$1.20` free dev + `$12.43` = `$13.39–$13.63` non-personal HF credits covers `B1-R + B2 + B3` (`$12.50` cap / `$9.14` expected) with **`$0.00` personal funds**.
- **Procedure-Derived Bootstrap P-Value Resolution (`sealed_eval_runner.py`, `plan_b_report.py`):** Replaced raw `0.00000` / fixed-floor reporting with dynamic procedure-derived resolution bounds (`step = min(1.0, 2 / B)`, Phipson–Smyth plus-one `2*(k+1)/(B+1)`, and tie-invariant monotone Holm step-down bounds). For the completed 4-arm sealed contrasts (`B=10,000`, two-sided `step=0.0002`, `m=9` contrasts/family), zero-tail contrasts report **`p_raw < 0.0002`**, **`p_holm < 0.0018`** (`p_holm_plus1 = 0.00180`); Final-300 contrasts report both exact family-clustered bootstrap p-values and root-paired p-values with resolution displays.
- **Verification:** `python -m pytest tests/edgethink/test_b1r_and_bootstrap_resolution.py tests/edgethink/test_edgethink_live_runner.py tests/edgethink/test_plan_b_report.py tests/edgethink/test_plan_b_end_to_end.py tests/edgethink/test_sealed_eval_runner.py tests/edgethink/test_edgethink_eval_suite.py tests/edgethink/test_verified_solver.py tests/edgethink/test_dataset_release_bundle.py tests/edgethink/test_prepare_trajectories.py tests/edgethink/test_mechanistic_error_audit.py -v -p no:cacheprovider` -> **`43 passed, 0 failed` (`32.89s`)**; `plan_b_campaign.py run --stage B1R --dry-run` validated (`36` blind items, `zero_gpu_launched: true`); `plan_b_bundles.py --stages B0,B1,B1R,B2,B3,B4 --dry-run` verified (`B1R` `$1.47 <= $1.50`, `release_approved: false`, `personal_funds_auto_spend_allowed: false`).





### 7. `$0.00` Pre-B1-R Hardening (Fresh Unseen Cal-36, P3072 Retirement, Partial-vs-Final Safeguard, No-Critique Deep Default, 4 Completed Diagnostics, Revised B3 Recosting & Full Git History Audit)
*Timestamp: `2026-12-10T05:20:00Z` | Base commit before this entry: `d8776a1e` | Actual spend: **`$0.00` across all providers** (CPU-only; zero GPU jobs, zero Baseten calls, zero personal funds, zero `reference/` access, `final_review: false`, pinned Halo 1.3.0 / immutable `H3-QAT-4` `83f8829e...`).*

- **Files Changed:** `scripts/edgethink/edgethink_live_runner.py`, `scripts/edgethink/plan_b_campaign.py`, `scripts/edgethink/plan_b_bundles.py`, `scripts/edgethink/plan_b_report.py`, `scripts/edgethink/humming_int3_probe_21c1.py`, `configs/edgethink/post_freeze_recovery_spec.json`, `docs/B1R_ENGINEERING_DIAGNOSIS_AND_PLAN.md`, `tests/edgethink/test_b1r_and_bootstrap_resolution.py`, `docs/RUN_LOG.md`.
- **Item 1 — Genuinely Fresh Unseen `B1-R` Pool (`36` Items, `seed = 2026121136`):** Generated untracked `artifacts/edgethink_eval/cal36_b1r_fresh_dev.jsonl` (`full_sha256 = 1a69e286d1b01b24960e30e9ede78fd26226bbe343cea9fc60a993a8173334a9`) & `cal36_b1r_fresh_inference_blind.jsonl` (`blind_sha256 = 103aad9a6fc1c7bfd8621afabaec223fe76397d976ab66afca372c33d981e432`) from existing frozen `Cal-72` families (`12` math, `10` STEM, `7` IFEval, `7` tool; `25/25` `Cal-72` families; `0` `Cal-72` instance overlap; `0` `Final-300` template-family overlap; `0` 5-level non-sealed contamination hits; strict blindness verified). Earlier `cal36_b1r_*` (`856adcf2...` / `b1dc74d9...`) preserved debug-only.
- **Item 2 — Retired `P3072` From Primary `Balanced`:** Added `ControllerPolicy.use_two_stage_p3072 = False` in B1-R v2 policies (starting from 1 completed `c0` on the shared nested `K=5` pool; legacy two-stage `P3072` retained strictly as opt-in negative-result control with original B1 SHA-256 parity intact) and fixed `matched_random` under single-shot mode to escalate strictly randomly at `balanced_core`'s empirical escalation rate without peeking at `c0` length/truncation.
- **Item 3 — Final-Answer vs. Partial Verification Safeguard:** Separated `VERIFIER_SCOPE_FINAL` (`final_answer_sufficient`) from `VERIFIER_SCOPE_PARTIAL` (`partial_check_only`). `balanced_verified` early-stops at `K=1` ONLY on `final_answer_sufficient` and NEVER terminates solely on `partial_check_only` (partial checks add a soft `+0.35` vote weight in `select_candidate` without stopping escalation).
- **Item 4 — No-Critique Default `Deep` + Optional Concise Candidate-ID Critique:** Default `Deep` (`enable_self_critique=False`) uses pure `policy.selector`; optional `deep_core_critique_exp` / `deep_verified_critique_exp` evaluate concise `\boxed{Option k}` candidate-ID selection (`max_tokens=2560`) on identical `K=5` pools, reporting `tie_breaking` vs. `majority_overruling` separately and billing 100% of failed critique tokens.
- **Item 5 — 4 Completed `$0` Diagnostics + Gold-Leakage Audit:**
  - *(a) `uniform_k3` IFEval drop (`78.6%` vs `85.7%` `fast_core`):* `uniform_k3` skips `fast_core`'s prompt-visible structural checker + targeted repair retry and votes on unique `response[:120]` singletons (`winning_cluster_size=1`), picking attempt 0 arbitrarily (`h3_qat_4`: `fast_standalone=10/14`, `fast_core=12/14`, `uniform_k3=11/14`).
  - *(b) 500-seed genuinely compute-matched random replay (archived `Cal-72` K=5 pools, `44` reasoning items):* `h3_qat_4` No-P3072 `AdapCore` `33/44` (`168.3k` tok) vs K-rand `31.60` / tok-rand `32.34 [31, 34]`; `AdapVer` `37/44` (`175.8k` tok) vs K-rand `31.80` / tok-rand `32.51 [31, 34]` (`+4.49`, `+3` above p95); `google_w4_qat` `34/44` & `35/44` vs `32.18` & `32.06`; `stock_bf16` `39/44` & `39/44` vs `36.30` & `36.25`.
  - *(c) Post-fix verifier false confirmations & gold-leakage:* `0 / 408` `confirmed_but_wrong` and `0 / 408` `falsified_but_right` across all 3 models (down from `9` & `1` pre-fix); `0` gold/reference fields in inference/controller code.
  - *(d) Exact sealed E2E `GPU-s`/correct (`590x3=1,770`/arm):* `h3_qat_4` **`0.8589 s/strict` | `0.8387 s/relaxed`** (`1,071.0s`, `$0.8181`) leads `trained_w4_4` (`0.9237 | 0.8946`), `google_w4_qat` (`1.4576 | 0.9741`), and `stock_bf16` (`1.1183 | 1.0008`).
- **Item 6 — Verification & Revised B3 Recosting:**
  - `python -m pytest -v -p no:cacheprovider` across 12 suites piped to `logs/latest.log`: **`62 passed, 0 failed` (`31.95s`)**; `plan_b_campaign.py run --stage B1R --dry-run` (`36` fresh blind items) and `plan_b_bundles.py --stages B0,B1,B1R,B2,B3,B4 --dry-run` exit `0`.
  - `python scripts/edgethink/gate12_probe.py check-env`: **`13 passed, 1 failed, 0 warnings, 1 skipped`** — sole failure is expected Windows-local `whitehalo_1_3_0` (`neither whitehalo nor halo is installed here`; GPU jobs run inside `vllm-0.32.0-1.3.0`), sole skip is `gpu`.
  - Revised no-P3072 shared-pool Stage `B3` recosting (`h3_qat_4 34m/$1.56`, `google_w4_qat 38m/$1.74`, `stock_bf16 48m/$2.20`): **`$3.56` expected / `$5.50` cap (`120m`)** — saves **`$2.34` exp (`-39.7%`) / `$2.60` cap (`-32.1%`)** vs legacy B3 (`$5.90 / $8.10`), giving `$3.49` cap headroom for `B1-R + B2 + Revised B3` (`$9.90 <= $13.39`) under conditional `$12.43` release with `$0.00` personal spend.
- **Item 7 — Full Reachable Git History Audit & Local Sanitized `public-b0-repro` Branch:** Audited `e4048dd7..HEAD` (`216` commits, `1,016` blobs): `0` secrets, `0` blobs `>= 10 MB`, `0` sealed `reference/` files, `0` quarantined NuminaMath solutions; however, `51` deleted historical `logs/` blobs (`11` containing local Windows user-directory paths) remain reachable in raw `work` history (`62.44 MB` added). Fixed the sole `HEAD` Windows path (`humming_int3_probe_21c1.py:9`) and prepared local sanitized branch `public-b0-repro` branching directly from `base_commit` (`e4048dd7...`) with one clean audited commit (`10.33 MB` added, `0` deleted `logs/`, `0` local Windows paths, `0` secrets, `final_review: false`; NOT pushed to `public`).
