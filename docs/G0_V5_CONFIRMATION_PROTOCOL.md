# G0 v5 Multi-Seed Confirmation Protocol (Locked Pre-Execution)

**Locked Date:** 2026-12-09 (committed strictly BEFORE launching or observing any confirmation GPU outcome)  
**Authoritative Incumbent:** `H3-QAT-4` (`johannn05/edgethink-h3-qat-4-fallback`, `model.safetensors` SHA-256 `83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3`, `5,914,469,108` B)  
**Challenger Under Confirmation:** `G0 v5` (`johannn05/edgethink-g0-cur1-packed`, `model.safetensors` SHA-256 `85c3304d576f11b5abdd83bcb12e5a1e97e6bc7be703a50e9058eae15f8b94ff`, `5,914,469,108` B)

---

## 1. Frozen Evaluation Inputs & Exact Seed Semantics

Both checkpoints run under the identical unmodified Halo/vLLM server (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `vllm serve ... --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.85 --enable-prefix-caching`, `concurrency=96`, `temperature=1.0`, `top_p=0.95`, `top_k=64`):

| Workload | File | Items | Seed Range | Frozen SHA-256 |
|---|---|---:|---|---|
| Frozen 710 Seed 0 (existing) | `artifacts/generation/retention/requests.jsonl` | 710 | `0 + idx` | `138ca5da059a5c8d07c610a4488ab3b941a560e0e32e626f2106da8c08702eb7` |
| Frozen 710 Seed 1 | `artifacts/generation/retention_seed1/requests.jsonl` | 710 | `100,000 + idx` | `2d2db1b2ad91f3f22758b89ac408e8a7c20bd68d852f1722068f181ac99d9b31` |
| Frozen 710 Seed 2 | `artifacts/generation/retention_seed2/requests.jsonl` | 710 | `200,000 + idx` | `d14ec035cfae50dd85941d6854174c6a72d7fa642a351843d5ac00b58e88add5` |
| `validation_160_v2` Items | `artifacts/wave_g2/validation_160_v2.jsonl` | 160 | — | `38d92699cae9d25a42755924eb94d92127988a3c0f4bad7a0c0721256ae86b52` |
| `validation_160_v2` Seed 0 (existing) | `artifacts/wave_g2/validation_160_v2_requests.jsonl` | 160 | `9,300,000 + idx` | `97933ac5ac8f3711b73a611f2d5daff13ac38ce9dc37eaefbb406666fb5fb932` |
| `validation_160_v2` Seed 1 | `artifacts/wave_g2/validation_160_v2_requests_seed1.jsonl` | 160 | `9,400,000 + idx` | `bab2a13039ef2004aa4e22939de3e2b6eea39a5b81dcf708a398c01fe72ed62b` |
| Server Sanity | `artifacts/generation/sanity.json` | 2 | `0` | `f3d53750d49ed13aec16620144ad73f6ce42d44412645b95c30f73978956cc27` |

- **Batching compatibility:** `G0 v5` Frozen 710 Seeds 1 & 2 and `validation_160_v2` Seed 1 share ONE unmodified `vllm serve` session (`26m` timeout = `$1.1917` worst-case on HF `rtx-pro-6000`). Matched `H3-QAT-4` `validation_160_v2` Seed 1 runs from verified `johannn05/edgethink-h3-qat-4-fallback` (`10m` timeout = `$0.4583` worst-case). Combined worst-case: **`$1.6500 <= $1.75` hard cap** (`~$0.82` expected).

---

## 2. Locked Promotion Criteria (All Must Hold to Recommend `G0 v5` Over `H3-QAT-4`)

`H3-QAT-4` is our immutable incumbent with existing B200 deployment verification, simpler 1-stage QAT training lineage, and established 3-seed Frozen 710 means (`dev_math` strict `56.44%`, relaxed `56.67%`, relaxed TPC `6,487.6`, truncation `8.89%`, `MMLU-Pro` `64.58%`, `IFEval` `83.13%`, `BFCL` `88.75%`). **An inconclusive or mixed result favors retaining `H3-QAT-4`.**

### Gate A — 3-Seed Frozen 710 Retention Floors (Zero Material Regression vs `H3-QAT-4`)
1. **`dev_math` strict (3-seed mean, `n=450` evals):** `>= 55.44%` (max `-1.00 pp` vs `56.44%`) AND every individual seed `>= 53.33%` (`80/150`).
2. **`dev_math` relaxed (3-seed mean, `n=450` evals):** `>= 55.67%` (max `-1.00 pp` vs `56.67%`).
3. **`MMLU-Pro` non-math (3-seed mean, `n=720` evals):** `>= 63.08%` (max `-1.50 pp` vs `64.58%`) AND STEM subset (`biology`, `chemistry`, `computer science`, `engineering`, `health`, `physics`) 3-seed mean within `-1.50 pp` of `H3-QAT-4`.
4. **`IFEval` overall (3-seed mean, `n=480` evals):** `>= 81.13%` (max `-2.00 pp` vs `83.13%`) AND every individual seed `>= 78.00%`.
5. **`BFCL` tool-use (3-seed mean, `n=480` evals):** `>= 87.25%` (max `-1.50 pp` vs `88.75%`).

### Gate B — Generation Health, Efficiency & Footprint Integrity
1. Zero failed requests, zero empty completions, zero prompt-token mismatches, exact packed `model.safetensors` SHA-256 (`85c3304d...`) and size (`5,914,469,108` B).
2. `dev_math` 3-seed relaxed TPC `<= 6,682` (`<= +3.0%` over `H3-QAT-4` `6,487.6`).
3. `dev_math` 3-seed truncation rate `<= 10.00%` (within `+1.11 pp` of `H3-QAT-4` `8.89%`).

### Gate C — Consistent Practical Capability Gain Over `H3-QAT-4`
Because `H3-QAT-4` already holds B200 verification and a simpler lineage, `G0 v5` must demonstrate a **consistent, non-noisy practical gain** on independent `validation_160_v2` (matched 2-seed, `n = 320` item-seed evals across `160` problem clusters):
1. **Pooled 2-seed gain:** `G0 v5 - H3-QAT-4 >= +2.50 pp` (`>= +8 / 320` net correct across seeds 0 + 1).
2. **Seed consistency:** Positive net gain (`G0 v5 > H3-QAT-4`) on **both** Seed 0 AND Seed 1 individually (no single-seed reversal).
3. **Stratum balance:** Neither `math` (`n=160` item-seeds) nor `stem` (`n=160` item-seeds) regresses by more than `-1.25 pp` (`-2 / 160` pooled).
4. **Statistical non-inconclusiveness:** Problem-clustered paired 2-seed 95% bootstrap CI lower bound **`> 0.00 pp`** (resampling the `160` problem clusters with both seeds intact, `10,000` resamples, `seed=20261209`). *Fallback if CI crosses 0 slightly:* acceptable ONLY if pooled `val160_v2` gain `>= +3.00 pp` across both seeds AND Frozen 710 `dev_math` relaxed 3-seed mean also beats `H3-QAT-4` by `>= +1.00 pp`. Otherwise the result is **INCONCLUSIVE -> RETAIN `H3-QAT-4`**.

---

## 3. Paired Statistical Methodology & Epistemic Rules

- **Problem-clustered paired uncertainty:** For both 3-seed Frozen 710 (`150/240/160/160` problem clusters) and 2-seed `validation_160_v2` (`160` problem clusters), per-problem mean difference `d_i = mean_s(G0_{i,s} - H3_{i,s})` is computed first; 95% CIs resample problem clusters (`10,000` bootstrap draws) and paired two-sided randomization / Student-t tests operate on cluster means `{d_i}` so repeated inference seeds on the same prompt are NEVER treated as independent items.
- **No equivalence claims from non-significance:** A non-significant p-value (`p > 0.05`) means insufficient evidence to reject equality, NOT proof of equivalence.
- **Inference-seed vs. training-seed replication:** Repeating inference seeds (`0, 1, 2`) on one trained checkpoint quantifies decoding variance on a fixed prompt set; it does **NOT** replicate training stochasticity across independent training runs.
- **No automatic promotion:** Even if all gates pass, this script outputs a recommendation only; actual flagship freeze and promotion require explicit owner decision.
