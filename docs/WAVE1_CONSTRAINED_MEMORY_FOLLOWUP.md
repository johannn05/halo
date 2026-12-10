# EdgeThink Wave 1 — Constrained-Memory Follow-Up Analysis & Costed Proposal

**Date:** 2026-12-08 (CPU-only audit, `$0.00` compute; grounded in `logs/23f/p03_constrained_memory_comparison.json` and live vLLM 0.32.0 logs `artifacts/memory_demo_23f/h3qat4_run1/budget_{8,12}gib.log`)  
**Hardware Disclosure (Strictly Preserved):** All P0.3 measurements and the proposed follow-up below are **allocation-constrained proxy runs on a 96 GB NVIDIA RTX PRO 6000** (`vllm-0.32.0-1.3.0`), **NOT** physical 8 GB or 12 GB consumer GPUs (whose memory bandwidth, CUDA driver context, desktop compositor overhead, and PCIe topology differ). We **never** claim physical 8 GB consumer GPU compatibility from an allocator-proxy measurement.

---

## 1. Exact Root-Cause Breakdown of P0.3 Overshoot (`+489 MiB` / `+511 MiB`)

In P0.3 (`memory_demo_23f.py`), `Google Official W4 QAT` (`11.08 GiB` resident weights, `13,641 MiB` peak) failed `OOM_STARTUP` at both 12 GiB and 8 GiB allocation caps (`0` KV cache), whereas `H3-QAT-4` (`5.73 GiB` resident weights) served both tiers cleanly (`32/32` requests completed, `5,335.8` and `4,075.2 tok/s`) **but** recorded `nvidia-smi` transient load peaks slightly above the nominal thresholds:
- **12 GiB tier (`12,288 MiB` nominal):** `loaded_used = 12,369 MiB`, `load_peak = 12,777 MiB` (**`+489 MiB`** over `12,288 MiB`), `serving_peak = 12,477 MiB`.
- **8 GiB tier (`8,192 MiB` nominal):** `loaded_used = 8,295 MiB`, `load_peak = 8,703 MiB` (**`+511 MiB`** over `8,192 MiB`), `serving_peak = 8,581 MiB`.

Inspecting line 88 of `artifacts/memory_demo_23f/h3qat4_run1/budget_12gib.log` and `budget_8gib.log` gives vLLM 0.32.0's **exact internal byte accounting** on the RTX PRO 6000 (`95.03 GiB` total, `94.49 GiB` free at startup):

| Memory Component (Live vLLM 0.32.0 Log) | 12 GiB Tier (`gpu_util=0.1255`) | 8 GiB Tier (`gpu_util=0.0837`) | Why It Caused `nvidia-smi` Overshoot |
|---|---:|---:|---|
| Model weights (`Humming` W3 + `Marlin` W4 + INT4 PLE) | `5.73 GiB` | `5.73 GiB` | Irreducible resident weights (`5.51 GiB` on disk) |
| Non-torch / CUDA driver & kernel context | `0.48 GiB` | `0.48 GiB` | Fixed CUDA runtime/cuBLAS/Humming context (`6.21 - 5.73 GiB`) |
| Peak activation during warmup/profiling (`max_num_batched_tokens=4096`) | **`0.64 GiB`** | **`0.64 GiB`** | Directly proportional to `max_num_batched_tokens` (`4096`)! |
| CUDA graph capture pool (`cudagraph_capture_sizes=[1..64]`, `FULL_AND_PIECEWISE`) | `0.13 GiB` spike (`0.07 GiB` steady) | `0.13 GiB` spike (`0.07 GiB` steady) | Warmup spike during graph capture + `torch.compile` AOT cache |
| Allocated KV cache (`vLLM` vs `vLLM`'s own fit recommendation!) | `5.08 GiB` (vLLM warned: **`4.86 GiB`** to fit!) | `1.10 GiB` (vLLM warned: **`0.88 GiB`** to fit!) | **`gpu_memory_utilization` overshot vLLM's own target by `0.22 GiB` (`225 MiB`)**! |
| PyTorch caching allocator reserved slack (visible in `nvidia-smi`) | `~0.30–0.45 GiB` | `~0.30–0.45 GiB` | Default allocator retains fragmented blocks during profiling spike |

**Critical Log Discovery:** vLLM 0.32.0 itself emitted at `[gpu_worker.py:1034]`:
> `Replace gpu_memory_utilization config with --kv-cache-memory=5214755221 (4.86 GiB) to fit into requested memory ... Current kv cache memory in use is 5.08 GiB.` (12 GiB tier)  
> `Replace gpu_memory_utilization config with --kv-cache-memory=945022563 (0.88 GiB) to fit into requested memory ... Current kv cache memory in use is 1.1 GiB.` (8 GiB tier)

---

## 2. Supported vLLM 0.32.0 Configuration Levers to Bring Actual Peaks Strictly Below `12,288` / `8,192 MiB`

Every lever below is natively supported in unmodified `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (verified in `budget_8gib.log` EngineCore config dump):

1. **Explicit KV cache byte cap (`kv_cache_memory_bytes` / `--kv-cache-memory`):**
   - Replaces coarse `gpu_memory_utilization` fraction (which rounds against 95.03 GiB total memory and overshot by `0.22 GiB`!) with an exact byte budget leaving explicit headroom for CUDA context + allocator slack:
     - 12 GiB nominal (`12,288 MiB`): `kv_cache_memory_bytes = 4_294_967_296` (`4.00 GiB`, `~112,000` KV tokens, `6.8x` concurrency at `16,384` ctx — frees **`1.08 GiB` / `1,106 MiB`** vs P0.3's `5.08 GiB`!).
     - 8 GiB nominal (`8,192 MiB`): `kv_cache_memory_bytes = 536_870_912` (`0.50 GiB`, `~9,300` KV tokens, `2.2x` concurrency at `4,096` ctx — frees **`0.60 GiB` / `614 MiB`** vs P0.3's `1.10 GiB`!).
2. **Smaller prefill activation chunk (`max_num_batched_tokens=1024`, `max_num_seqs=8` or `16`):**
   - Cuts the `0.64 GiB` (`655 MiB`) profiling activation peak by roughly `50–70%` (`~350–450 MiB` reduction in transient peak during startup profiling!).
3. **Bounded CUDA graph capture or eager mode (`compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8]}` or `enforce_eager=True`):**
   - Cuts the `0.13 GiB` graph-capture spike and `torch.compile` warmup temporary buffers (`~100–250 MiB` transient peak savings); we test both `cudagraph_capture_sizes=[1,2,4,8]` (retaining fast decode throughput!) and `enforce_eager=True` (strict minimum peak).
4. **Fragmentation control (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`):**
   - Prevents PyTorch's caching allocator from reserving extra 20–64 MiB blocks on top of peak activation that stay counted in `nvidia-smi memory.used`.
5. **Optional FP8 KV cache (`kv_cache_dtype="fp8"`):**
   - Secondary ablation: doubles admitted KV-token capacity within the exact same `kv_cache_memory_bytes` (`0.50 GiB` -> `~18,600` tokens at 8 GiB tier) without raising VRAM peak (accuracy check required before claiming equivalence).

**Expected Projected Actual Peaks (`nvidia-smi`):**
- **12 GiB tier (`kv_cache_memory_bytes=4.0 GiB`, `max_num_batched_tokens=1024`, `max_num_seqs=16`, `expandable_segments:True`):**
  `6.21 GiB (weights+ctx) + ~0.25 GiB (act) + 0.05 GiB (graph) + 4.00 GiB (KV) + ~0.25 GiB (allocator) ≈ 10.76 GiB` (`~11,020 MiB <= 12,288 MiB`, **`> 1,200 MiB` margin**!).
- **8 GiB tier (`kv_cache_memory_bytes=0.50 GiB`, `max_num_batched_tokens=1024`, `max_num_seqs=8`, `cudagraph_capture_sizes=[1,2,4,8]` or `enforce_eager=True`, `expandable_segments:True`):**
  `6.21 GiB (weights+ctx) + ~0.25 GiB (act) + 0.03 GiB (graph) + 0.50 GiB (KV) + ~0.25 GiB (allocator) ≈ 7.24 GiB` (`~7,415 MiB <= 8,192 MiB`, **`> 750 MiB` margin**!).
- Meanwhile, `Google Official W4 QAT` remains structurally impossible at `8 GiB` (`11.08 GiB` weights alone `> 8.00 GiB`) and near-impossible at `12 GiB` (`11.08 + 0.48 = 11.56 GiB` leaves `< 0.44 GiB` before activations/KV).

---

## 3. Costed Follow-Up Proposal (PROPOSAL ONLY — ZERO JOBS LAUNCHED)

- **Scope:** Extend `scripts/edgethink/memory_demo_23f.py` with a `--strict-peak-profile` mode testing `H3-QAT-4` (`johannn05/edgethink-h3-qat-4-fallback`) at:
  1. `12 GiB` strict-peak config (`kv_cache_memory_bytes=4 GiB`, `max_num_batched_tokens=1024`, `max_num_seqs=16`, `cudagraph_capture_sizes=[1,2,4,8]`, `expandable_segments:True`), verifying `actual_peak_used_mib <= 12288` (`within_target_budget_mib: true`) + measuring `c=1` ms/tok and `c=16` tok/s.
  2. `8 GiB` strict-peak config (`kv_cache_memory_bytes=0.5 GiB`, `max_num_batched_tokens=1024`, `max_num_seqs=8`, testing BOTH `cudagraph_capture_sizes=[1,2,4,8]` AND `enforce_eager=True`), verifying `actual_peak_used_mib <= 8192` (`within_target_budget_mib: true`) + measuring `c=1` ms/tok and `c=8` tok/s.
- **Hardware & Cost Estimate:**
  - `1× HF rtx-pro-6000` (`$2.75/h`), `vllm-0.32.0-1.3.0`.
  - Expected wall time: **`~5.5 minutes`** (3 engine starts on cached `5.91 GB` checkpoint) -> **`~$0.25` actual HF** (`10m` timeout hard cap = **`$0.46` HF**, `$0.00` Modal, `$0.00` Baseten).
- **Mandatory Disclosure Retained:** Even if `actual_peak_used_mib <= 8192` succeeds, the result will be reported strictly as *"served under an actual `nvidia-smi` peak `<= 8,192 MiB` on a 96 GB RTX PRO 6000 allocator-proxy"* — **never** as verified execution on a physical 8 GB consumer GPU.
