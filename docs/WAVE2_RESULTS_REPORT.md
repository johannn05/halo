# EdgeThink Wave 2 — Live GPU Empirical Results (Items B & D) and Held/Pending Items (Items A & C)

**Date:** 2026-12-09  
**Repository Commits:** `53436a6e` (Item D), `7b75b0dc` (Item B)  
**Actual Wave 2 Paid Expenditure:** **`$0.7517` HF** (`$0.2979` Item B + `$0.4538` Item D) vs `$6.58` HF hard cap; **`$0.00` Modal** (vs `$0.25` cap); **`$0.00` Baseten**; **`$0.00` personal**.  
**Reserves Untouched:** `$20` HF / `$30` Modal protected reserves, `$16` HF / `$9` Modal final-validation allocations, `$30` personal funds.

---

## 1. Item A — G0 Matched 75-Step Continuation: **KEPT DISABLED (PENDING OWNER CLEARANCE)**

- **Status:** **NOT RUN / LAUNCH-DISABLED** (`configs/edgethink/wave_g_g0_curated.yaml` retains `dataset_sha256: null`).
- **Reason:** The Wave 2 directive contained the unfilled placeholder `[INSERT ACTUAL FIVE-PART CHECK RESULTS AND EXPLICIT G0 AUTHORIZATION HERE.]`, with explicit instruction that an unfilled placeholder is not authorization.
- **Preserved Artifacts & Protocol:** Frozen G0 v4 dataset (`269352d4...`), `--stop-at-pause` flag in `scripts/edgethink/wave_g_train.py`, stage-by-stage Modal archival storage plan (`docs/WAVE_G_G0_75STEP_PROTOCOL.md`), and `$0.00` Modal / `$0.00` HF spent.
- **G0 Promotion Verdict:** **`PENDING OWNER CLEARANCE / NOT EXECUTED`**. Exact five-part owner-only scoped contamination-check commands are reproduced verbatim in the morning handoff and `docs/WAVE_G_G0_75STEP_PROTOCOL.md`.

---

## 2. Item B — Forced Reasoning-Budget Stage 0 (50-Item Diagnostic): **COMPLETED — STAGE 1 GATE FAILED (RETIRED)**

- **HF Job:** `6b18cb676c8590431153231d` (`edgethink-w2-rb-stage0-run1`), `rtx-pro-6000`, `COMPLETED` in **`6m 30s`** (`383.2 s` script wall), actual cost **`$0.2979` HF** (cap `$0.64`).
- **Model:** `H3-QAT-4` (`johannn05/edgethink-h3-qat-4-fallback`, SHA-256 `83f8829e...`), unmodified `halo:vllm-0.32.0-1.3.0`, `--reasoning-parser gemma4`.
- **Dataset:** 50 deterministic `dev_math` prompts (`06d2c560...`, zero golds uploaded). All **6/6** conditions completed cleanly (`all_conditions_complete: true`).
- **Artifacts:** `artifacts/reasoning_budget_w2/stage0_run1/` and `logs/reasoning_budget/w2_rb_stage0_summary.json`.

### Matched Stage 0 Results (`n = 50` per condition)

| Condition | Total Budget | Think Budget (`T`) / Reserve (`R`) | Concise Prompt | Strict Correct (`n=50`) | Delta vs Matched Control (`95%` CI) | Channel Closed | Boxed Valid | Truncated | Thought Tok (Med / Max) | Answer Tok (Med / Max) | Tokens / Correct | GPU-s / Correct |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `b1024_concise_cutoff_a` | `1,024` | none (hard cutoff) | Yes | `5/50` (`10.0%`) | baseline | `20%` | `12%` | `88%` | `1021 / 1021` | `0 / 328` | `9,841` | `5.23` |
| `b1024_concise_closure_b` | `1,024` | `T=768 / R=256` | Yes | `6/50` (`12.0%`) | **`+1/50` (`+2.0 pp [0.0, +6.0]`)** | `84%` | `16%` | **`84%`** | `766 / 1019` | `254 / 284` | `8,110` | `2.18` |
| `b2048_cutoff_a` | `2,048` | none (hard cutoff) | No | `11/50` (`22.0%`) | baseline | `50%` | `30%` | `70%` | `2034 / 2045` | `10 / 781` | `8,309` | `2.42` |
| `b2048_closure_b` | `2,048` | `T=1536 / R=512` | No | `12/50` (`24.0%`) | **`+1/50` (`+2.0 pp [-4.0, +8.0]`)** | **`100%`** | `34%` | **`64%`** | `1534 / 1535` | `510 / 723` | `7,659` | `2.17` |
| `b4096_cutoff_a` | `4,096` | none (hard cutoff) | No | **`24/50` (`48.0%`)** | baseline | `90%` | `78%` | `22%` | `1777 / 4093` | `693 / 1484` | `5,596` | `1.85` |
| `b4096_closure_b` | `4,096` | `T=3584 / R=512` | No | **`21/50` (`42.0%`)** | **`-3/50` (`-6.0 pp [-16.0, +2.0]`)** | **`100%`** | `74%` | `24%` | `2062 / 3582` | `730 / 1483` | `6,665` | `2.18` |

*Strictly Separated Retrospective Reference (unconstrained 8,192 archived `H3-QAT-4` seed-0 on the same 50 prompts):* `full_8192 = 33/50` (`66.0%`), `A@1024 = 5/50`, `A@2048 = 11/50`, `A@4096 = 27/50`. Notice `b4096_cutoff_a` (`24/50`) differs from retrospective `A@4096` (`27/50`), confirming retrospective `A@B` cannot be conflated with live truncated generation.

### Stage 1 Gate Verdict & Mechanistic Finding
- **Stage 1 Gate (`>= +3/50` net gain vs matched control AND `<= 35%` post-closure truncation):** **FAILED ON ALL THREE PAIRS** (`b1024`: `+1`, `84%` trunc; `b2048`: `+1`, `64%` trunc; `b4096`: `-3` [1 rescue vs 4 regressions], `24%` trunc).
- **Mechanism:** Although native vLLM `thinking_token_budget` reliably closes `<channel|>` (`100%` at `B=2048` and `B=4096`, `0` leaked tags; `84%` at `B=1024` with system prompt), forcing premature channel closure causes Gemma 4 E4B to **spill its unfinished derivation into the visible answer channel**, exhausting even a 512-token answer reserve (`64%` post-closure truncation at `B=2048`) and prematurely cutting off near-complete trajectories at `B=4096` (`-6.0 pp`).
- **Decision:** **Do NOT launch Stage 1** (saves `~$2.52` HF). Forced reasoning-budget closure is retired as a negative empirical finding.

---

## 3. Item C — Style-Controlled Predictive Likelihood: **PREPARED & HELD PENDING G0**

- **Status:** **HELD (`$0.00` spent)** per directive *"Hold Item C until G0 completes"*.
- **Prepared Infrastructure:** Independently authored 60-problem math evaluation corpus with 2 equivalent concise solution styles on a 20-problem subset + full-solution / equation-token / final-answer masks + runner supporting 7 models (incl. G0) or `--skip-g0` (6 models) within a strict `17m` (`$0.7792 <= $0.78`) timeout and per-model packed likelihood canaries. Ready to launch immediately upon owner decision (after G0 completes or if owner authorizes 6-model execution without G0).

---

## 4. Item D — Strict Peak-Memory Verification (`H3-QAT-4`): **STRICT `< 12,288 MiB` VERIFIED; `8,192 MiB` STARTUP SPIKE REMAINS `+555 MiB`**

- **HF Job:** `6b18ca74126924c4c852120d` (`edgethink-23f-mem-strict-peak-run1`), `rtx-pro-6000`, `ERROR` at **`9m 54s`** (`$0.4538` actual HF <= `$0.46` cap).
- **What Completed Before Timeout:** Incremental publishing saved complete results for BOTH CUDA-graph profiles (`strict_12gib_cudagraph` in `195.2 s` and `strict_8gib_cudagraph` in `152.7 s`, `365.7 s` cumulative with `12.9 s` model download; SHA-256 verified `83f8829ee171...`). Only the 3rd optional profile (`strict_8gib_eager`, ungraphed `enforce_eager=True`) exceeded the remaining ~228 s wall window.
- **Artifacts:** `artifacts/memory_demo_23f/strict_peak_run1/report.json` and `.log` files.

### Measured Memory & Serving Telemetry (`H3-QAT-4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `cudagraph=[1,2,4,8]`)

| Profile | Target Ceiling | Weights (`model_runner`) | CUDA Graph Footprint | Startup/Init Peak (`load_peak`) | Steady-State Resident (`loaded`) | `c=1` Peak | `c=32` Serving Peak | **Overall Measured Peak** | **Strict `< Ceiling`?** | KV Tokens / Max Concurrency | `c=1` Med Latency | `c=32` Completion / Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`strict_12gib_cudagraph`** (`kv=4 GiB, ctx=16384, seqs=16`) | `12,288 MiB` | `5.62 GiB` | `0.09 GiB` | **`11,887 MiB`** | `11,695 MiB` | `11,723 MiB` | `11,763 MiB` | **`11,887 MiB` (`11.61 GiB`)** | **YES (`+401 MiB` headroom)** | `187,848` (`11.47x` @ 16k) | `4.532 ms/tok` (`220.6 tok/s`) | `32/32` (`100%`) / `578.2 tok/s`* |
| **`strict_8gib_cudagraph`** (`kv=0.5 GiB, ctx=4096, seqs=8`) | `8,192 MiB` | `5.62 GiB` | `0.09 GiB` | **`8,747 MiB`** | **`8,117 MiB`** | **`8,139 MiB`** | **`8,165 MiB`** | **`8,747 MiB` (`8.54 GiB`)** | **NO (`+555 MiB` init spike)** | `12,690` (`3.10x` @ 4k) | `4.539 ms/tok` (`220.3 tok/s`) | `32/32` (`100%`) / `1,677.3 tok/s` |
| `strict_8gib_eager` (`enforce_eager=True`) | `8,192 MiB` | — | — | — | — | — | — | timed out (`9m 54s` job cap) | **UNFINISHED** | — | — | — |

*\*Note on `strict_12gib_cudagraph` `c=32` throughput (`578.2 tok/s`):* The `strict_12gib_cudagraph.log` records a first-inference Triton JIT warning (`kernel_unified_attention`) during the timed `c=32` window (`56.67 s`), whereas the immediately following `strict_8gib_cudagraph` profile hit warm Triton cache (`19.54 s` = `1,677.3 tok/s` for identical `32,768` tokens at `max_num_seqs=8`).

### Critical Allocator-Proxy Disclosure
- **All measurements were collected on an allocation-constrained 96 GB NVIDIA RTX PRO 6000, NOT on physical 8 GB or 12 GB consumer GPUs.**
- **What IS verified:** With supported vLLM flags (`kv_cache_memory_bytes`, `max_num_batched_tokens=1024`, `cudagraph_capture_sizes=[1,2,4,8]`, `expandable_segments:True`), `H3-QAT-4` keeps its **entire lifecycle peak** (model load + `torch.compile` + CUDA graph capture + `c=1` + `c=32` serving at 16k context / 187,848 KV tokens) strictly below **`12,288 MiB`** (`11,887 MiB`, `+401 MiB` headroom) using native `HummingLinearKernel` + `MarlinLinearKernel`.
- **What is NOT verified (8 GB honesty):** At the `8,192 MiB` target, steady-state (`8,117 MiB`), `c=1` (`8,139 MiB`), and `c=32` serving (`8,165 MiB`) all sit strictly below `8,192 MiB` (an improvement of `-930 MiB` vs P0.3's `9,677 MiB` peak!), **but the transient engine-init spike still reached `8,747 MiB` (`+555 MiB` over 8 GiB)**. Therefore we explicitly **do NOT claim verified physical 8 GB consumer GPU compatibility** (where driver/OS overhead plus that `+555 MiB` init spike would OOM without disabling `torch.compile` or offloading).
