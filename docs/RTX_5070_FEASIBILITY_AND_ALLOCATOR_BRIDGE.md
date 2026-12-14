# EdgeThink — Physical RTX 5070 (12 GB) Feasibility & Allocator-Proxy Bridge

> **Generated:** `2026-12-11T10:23:41Z` (CPU-only, `$0.00` spent; schema `edgethink.rtx5070_feasibility_bridge.v1`).  
> **Mandatory Hardware Disclosure (`physical_hardware_verified: false`):** All empirical numbers below come from 96 GB NVIDIA RTX PRO 6000 (Blackwell sm_120) allocation-constrained proxy runs (vllm-0.32.0-1.3.0). Physical RTX 5070 (12 GB) and RTX 5060 (8 GB) figures are analytical engineering projections until measured on real silicon.  
> **Worktree Coordination Note:** This analytical bridge complements (and intentionally does NOT duplicate or overwrite) `scripts/edgethink/consumer_gpu_smoke.py` and `docs/CONSUMER_GPU_DEPLOYMENT_RUNBOOK.md` owned by the concurrent `work-cpu-lockin` branch.

---

## 1. Empirical Baseline: 96 GB RTX PRO 6000 (`sm_120`) Allocator-Proxy Results

Grounded directly in `logs/23f/p03_constrained_memory_comparison.json` and `artifacts/memory_demo_23f/strict_peak_run1/report.json` (`vllm-0.32.0-1.3.0`):

| Model & Profile | Disk / Loaded Weights | KV Budget & Capacity | Steady `nvidia-smi` | Load Peak `nvidia-smi` | Serving Peak (`c=32`) | Target Cap Status | Decode Speed (`c=1`) |
|---|---:|---|---:|---:|---:|---|---:|
| **`H3-QAT-4` `strict_12gib_cudagraph`** | `5.51` / `5.62 GiB` | `4.00 GiB` (`187,848` tok, `11.47x` @ 16k) | `11,695 MiB` | **`11,887 MiB`** | `11,763 MiB` | **PASS** (`+401 MiB` under `12,288 MiB`) | `4.532 ms/tok` |
| **`H3-QAT-4` `strict_8gib_cudagraph`** | `5.51` / `5.62 GiB` | `0.50 GiB` (`12,690` tok, `3.10x` @ 4k) | `8,117 MiB` | `8,747 MiB` | `8,165 MiB` | Load spike `+555 MiB` (steady `<= 8,192 MiB`) | `4.539 ms/tok` |
| **`H3-QAT-4` P0.3 `12 GiB` (`gpu_util`)** | `5.51` / `5.73 GiB` | `5.08 GiB` (`142,621` tok) | `12,369 MiB` | `12,777 MiB` | `12,477 MiB` | Overshot `+489 MiB` (`gpu_util` rounding) | `4.506 ms/tok` |
| **`Google Official W4 QAT` P0.3 `12 GiB`** | `10.72` / `11.08 GiB` | `0` (failed) | `0` | `13,641 MiB` | — | **`OOM_STARTUP`** (`No available memory for cache blocks`) | — |
| **`Stock BF16` (Option C / `#22F`)** | `14.89` / `15.20 GiB` | `0` (impossible) | — | `> 15,565 MiB` | — | **Structurally impossible on 12 GB** (`-3.5 GiB` weight deficit alone) | — |

**Key Forensic Finding on Startup Peak Spikes:** strict_8gib_cudagraph.log:34 ran multimodal video encoder warmup ('profiled with 1 video items of the maximum feature size', 25.2 s) because --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' was not passed. Steady serving peak (8,165 MiB) stayed below 8,192 MiB. Passing `--limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'` eliminates this unnecessary `~630 MiB` startup spike for text-only reasoning deployments.

---

## 2. Exact Gemma-4 E4B Hybrid KV-Cache Architecture (`config.json` vs. Live vLLM)

- **Layer structure:** `42` total layers (`35` sliding-window `W=512` + `7` full-attention), with **`num_kv_shared_layers = 18`** so only **`24` layers** store unique KV caches (`4` full-attention layers at `head_dim=512` + `20` sliding-attention layers at `head_dim=256`, `num_kv_heads=2`, BF16).
- **Per-token KV cost:** `16,384 B/tok` across full-attention KV layers (`256.0 MiB` per 16k request) + `40,960 B/tok` across sliding layers capped at `W=512` (`20.0 MiB` per request), vs `2688.0 MiB` for a hypothetical dense 42-layer model (~`9×` smaller KV footprint at 16k!).
- **Cross-check against live vLLM `0.32.0` (`strict_peak_run1`):** Empirical hybrid page allocation is **`22,864.1 B/tok`** at `max_model_len=16384` (`187,848` tokens in `4.0 GiB`, `11.47x` concurrency) and **`42,306.6 B/tok`** at `max_model_len=4096` (`12,690` tokens in `0.5 GiB`, `3.10x` concurrency).

---

## 3. UNVERIFIED Analytical Physical VRAM Projections (RTX 5070 `12,227 MiB` & RTX 5060 `8,151 MiB`)

> **STRICTLY UNVERIFIED UNTIL PHYSICAL HARDWARE EXECUTION (`physical_hardware_verified: false`):** Every memory peak, margin, KV capacity, and verdict below is an analytical engineering projection from 96 GB RTX PRO 6000 logs — NOT a physical consumer-GPU measurement.

| Scenario (UNVERIFIED Projection) | Physical / Usable MiB | Weights + Ctx + Graph + Slack | KV Cache MiB | Warmup / MM Spike | Projected Peak MiB *(unverified)* | Margin MiB *(unverified)* | Est. KV Tokens *(unverified)* | Analytical Verdict *(unverified)* |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `rtx5070_headless_as_tested_4gib_kv_with_mm_warmup` | `12,227` / `12,077` | `7,100` | `4,096` | `452` | **`11,648`** | **`+429`** | `187,848` (`11.47x` @ `16384`) | `FEASIBLE_TIGHT_MARGIN` |
| `rtx5070_headless_recommended_3gib_kv_text_only` | `12,227` / `12,077` | `6,800` | `3,072` | `260` | **`10,132`** | **`+1,945`** | `140,886` (`8.60x` @ `16384`) | `FEASIBLE_WITH_SAFETY_MARGIN` |
| `rtx5070_headless_conservative_2.5gib_kv_text_only` | `12,227` / `12,077` | `6,800` | `2,560` | `260` | **`9,620`** | **`+2,457`** | `117,405` (`7.17x` @ `16384`) | `FEASIBLE_WITH_SAFETY_MARGIN` |
| `rtx5070_linux_desktop_xorg_2.5gib_kv_text_only` | `12,227` / `11,477` | `6,800` | `2,560` | `260` | **`9,620`** | **`+1,857`** | `117,405` (`7.17x` @ `16384`) | `FEASIBLE_WITH_SAFETY_MARGIN` |
| `rtx5070_windows_wddm_wsl2_1.5gib_kv_text_only` | `12,227` / `10,827` | `6,800` | `1,536` | `260` | **`8,596`** | **`+2,231`** | `70,443` (`4.30x` @ `16384`) | `FEASIBLE_WITH_SAFETY_MARGIN` |
| `rtx5060_8gb_headless_stretch_0.5gib_kv_text_only_eager` | `8,151` / `8,001` | `6,705` | `512` | `260` | **`7,477`** | **`+524`** | `12,690` (`3.10x` @ `4096`) | `FEASIBLE_TIGHT_MARGIN` |
| `comparator_google_w4_qat_on_rtx5070_headless` | `12,227` / `12,077` | `12,296` | `512` | `260` | **`13,068`** | **`-991`** | `12,690` (`3.10x` @ `4096`) | `PROJECTED_OOM` |
| `comparator_stock_bf16_on_rtx5070_headless` | `12,227` / `12,077` | `16,515` | `512` | `260` | **`17,287`** | **`-5,210`** | `12,690` (`3.10x` @ `4096`) | `PROJECTED_OOM` |

---

## 4. `sm_120` Kernel Readiness, Bandwidth Projection & Mandatory Physical Checks

- **Blackwell `sm_120` ISA Parity (`proxy_and_target_isa_match: true`):** Live logs (`strict_12gib_cudagraph.log:51`) confirm RTX PRO 6000 already runs FlashInfer `120f` (`sm_120`) alongside all 5 required kernels: `HummingLinearKernel (asymmetric W3-affine g=64)`; `MarlinLinearKernel (symmetric W4 g=64)`; `CompressedTensorsEmbeddingWNA16Int (INT4 per-layer embeddings)`; `AttentionBackendEnum.TRITON_ATTN (heterogeneous 256/512 head_dim)`; `FlashInfer 0.7.0.post1 top-p/top-k sampler`.
- **UNVERIFIED Memory-Bandwidth `c=1` Decode Projection (`physical_hardware_verified: false`):** RTX 5070's `672 GB/s` GDDR7 is `2.67×` slower than RTX PRO 6000's `1792 GB/s`. Scaling the measured `4.532 ms/tok` (`220.7 tok/s`) yields an **unverified analytical projection** of **`9.67–13.90 ms/tok`** (midpoint `12.09 ms/tok`, **`~72–103 tok/s`**) on physical RTX 5070 — MUST NOT be reported as measured throughput until run on real silicon.
- **Recommended Physical RTX 5070 Headless Launch Profile (for Priority 4 validation once authorized — apply text-only flags symmetrically across all 3 arms in `consumer_gpu_smoke.py`):**
  - `kv_cache_memory_bytes = 3_221_225_472` (`3.0 GiB`, `+1,945 MiB` unverified projected safety margin, `~140,886` KV tokens, `8.60×` @ 16k; drop to `2.5 GiB` = `2_684_354_560` for maximum headroom)
  - `limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0}` (eliminates the observed `~630 MiB` / `25 s` multimodal video warmup spike on text-only tasks)
  - `max_model_len=16384` (or matched `2048`/`4096`/`8192` smoke ladder), `max_num_batched_tokens=1024`, `max_num_seqs=8`, `cudagraph_capture_sizes=[1, 2, 4, 8]` (or `[1]`/`[1, 2, 4]`), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- **Why Physical Silicon Verification Remains Required:**
  - Host NVIDIA Linux driver >= 580 (recommended >= 595) native CUDA 13.0.2 compatibility with halo:vllm-0.32.0-1.3.0 (VLLM_ENABLE_CUDA_COMPATIBILITY=0)
  - Hard physical 12,227 MiB (RTX 5070) / 8,151 MiB (RTX 5060) OOM boundary during torch.compile + CUDA graph warmup (soft cap on 96 GB hides transient spikes)
  - Smaller L2 cache (48 MB vs 96 MB) and 2.67x lower GDDR7 bandwidth affecting actual tok/s and latency
  - Host system RAM (>= 28 GB required, 32 GB recommended vs 228 GB proxy) and >= 60 GB disk during safetensors loading and torch.compile AOT caching
