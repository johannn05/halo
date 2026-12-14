# EdgeThink Wave 1 — Forced Reasoning-Budget 16-Prompt Live Smoke Report & Sweep Plan

**Execution:** HF `rtx-pro-6000` (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`), job `6b1892f06c8590431152ce98` (`edgethink-w1-rb-rb-smoke-run1`), wall time **`4m 54s` (`294 s`)** -> **`$0.2246` actual HF spend** (`<= $0.55` cap).  
**Model:** `H3-QAT-4` (`johannn05/edgethink-h3-qat-4-fallback`, `model.safetensors` SHA-256 `83f8829e...` verified).  
**Prompts:** Deterministic first 16 `dev_math` items from `artifacts/generation/retention/requests.jsonl` (`72132dfb...`; 15 items with unconstrained baseline length `1,161..8,192` tokens + 1 natural short control `dev_math-2300` at `878` tokens; zero golds uploaded).  
**Summary JSON:** `logs/reasoning_budget/w1_rb_smoke_summary.json`

---

## 1. Runtime Compatibility & Genuine Enforcement Verdict (NOT HTTP 200 Alone!)

Launched unmodified `vllm serve` with `--reasoning-parser gemma4 --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.85 --enable-prefix-caching` (leaving `VLLM_USE_V2_MODEL_RUNNER` unset so the image's pinned Model Runner V2 handles `ThinkingBudgetState`).

| Verification Criterion | Observed Live Evidence (`B_total = 1024`, `thinking_token_budget = 768`, `reserve = 256`) | Verdict |
|---|---|---|
| **Prompt token-ID parity** (`/v1/completions` vs `/v1/chat/completions`) | **`16/16` exact token-ID match** (`0` diffs) | **PASS** |
| **`/v1/completions` interface compatibility** | HTTP `200` AND **genuinely enforced** on both 2-prompt probe (`766` thought + `254` answer = `1024` vs `1021` thought + `0` answer in Condition A) AND full 16-prompt run! | **PASS (GENUINELY ENFORCED)** |
| **`/v1/chat/completions` interface compatibility** | HTTP `200` AND **genuinely enforced** (`max_thought = 766` vs `1021` in Condition A; `0/16` violations `> 768`!) | **PASS (GENUINELY ENFORCED)** |
| **1. Actual thinking-token counts** (tokenized `reasoning`) | Cutoff A: `[462, 1021.0, 972.1, 1021]` (`15/16 > 768`). Closure B: **`[462, 766.0, 746.9, 766]`** (`16/16 <= 768`!) | **VERIFIED** |
| **2. Reasoning-channel closure** (`<channel|>`) | Cutoff A: `2/16` (`12.5%`). Closure B: **`16/16` (`100.0%`)**, **`0` leaked channel tags**, **`0` malformed transitions**! | **VERIFIED** |
| **3. Remaining final-answer token allowance** | Exact **`254` tokens** remaining on every one of the `15` forced items (`766 + 254 + 4 special = 1024`); natural short control used `462` thought + `322` answer = `789`. | **VERIFIED** |
| **4. Total generation limit (`<= 1024`)** | **`16/16` (`100.0%`) strictly `<= 1024`** (`max = 1024`, `mean = 1009.3`) | **VERIFIED** |
| **5. Truncation & `\boxed{}` formatting validity** | **CRITICAL NEGATIVE FINDING:** Even after clean forced `<channel|>` closure at token 766, **`15/16` (`93.75%`) STILL hit `finish_reason="length"` inside the 254-token answer tail** and only **`1/16` (`6.25%`) emitted `\boxed{}`**! | **BEHAVIORAL BOTTLENECK** |
| **6. Gradability & strict math accuracy** | **`1/16` (`6.25%`)** on Closure B — identical to Cutoff A (`1/16`) and Retrospective `A@1024` (`1/16`), **`0` rescues / `0` regressions**! | **ZERO GAIN AT `B=1024, R=256`** |

---

## 2. Strict Separation of the Three Regimes (`n = 16` Matched `dev_math` Prompts, `H3-QAT-4`)

| Regime | Strict Definition | Closed Channel | Truncated (`length`) | `\boxed{}` Valid | Strict Math Correct | Mean Thought / Answer / Total Tok |
|---|---|---:|---:|---:|---:|---:|
| **1. Retrospective `A@1024`** | Post-hoc filter (`num_tokens <= 1024`) on unconstrained `8,192`-cap baseline (`10/16 = 62.5%` full-budget) — **NOT an inference policy** | `1/16` (`<= 1024`) | n/a | `1/16` (`<= 1024`) | `1/16` (`6.25%`) | n/a (unconstrained median `~3,340`) |
| **2. Live Condition A — Hard Cutoff** | `max_tokens=1024`, no `thinking_token_budget` (`/v1/chat/completions`; identical on `/v1/completions`) | `2/16` (`12.5%`) | `15/16` (`93.75%`) | `1/16` (`6.25%`) | `1/16` (`6.25%`) | `972.1 / 33.9 / 1,009.3` |
| **3. Live Condition B — Forced Closure** | `max_tokens=1024, thinking_token_budget=768` (256-tok reserve, `/v1/chat/completions`; identical on `/v1/completions`) | **`16/16` (`100.0%`)** | `15/16` (`93.75%`) | `1/16` (`6.25%`) | `1/16` (`6.25%`) | **`746.9 / 258.2 / 1,009.3`** |

### Root-Cause Inspection of Post-Closure Truncation (`chat_closure_b.jsonl`)
Inspecting the forced completions (`dev_math-18033`, `dev_math-38969`, `dev_math-7920`) reveals the exact mechanism:
- Upon forced `<channel|>` insertion at token 766, Gemma-4 E4B cleanly exits thought — **and immediately begins writing a verbose textbook derivation from Step 1** (*`"The function is given by ... Step 1: Calculate the derivative ... Step 2: ..."`*), re-deriving work already done inside thought and exhausting all `254` reserved tokens before reaching `\boxed{}`!
- **Why this `$0.22` smoke was essential:** Launching a naive `$2.52` 4-model sweep with `answer_reserve=256` at `B=1024` would have produced near-zero rescues at `B=1024` for purely formatting reasons!

---

## 3. Revised Costed Plan for Full Four-Model Sweep (NOT LAUNCHED — REQUIRES EXPLICIT AUTHORIZATION)

Because `vllm-0.32.0-1.3.0` enforces `thinking_token_budget` cleanly on **both** endpoints, AND because `reserve=256` at `B=1024` fails due to verbose textbook-style restatement inside the answer channel, any Wave 2 sweep MUST be **staged with an explicit cheap gate and hard stop rules**:

### Stage 0 — Mandatory Reserve/Budget Gate (`H3-QAT-4` only, `dev_math` 50-item subset, seed 0)
- **Test matrix:** `H3-QAT-4` on `50` `dev_math` prompts across `B_total ∈ {2048, 4096}` with **`answer_reserve = 512`** (`thinking_token_budget ∈ {1536, 3584}`) vs matched Condition A hard cutoffs (`2048, 4096`), PLUS a concise final-answer instruction arm (`"After finishing your reasoning, output only the concise final answer in \\boxed{}."`) at `B = 1024` (`reserve = 256`).
- **Hardware & Verified Hard Cap:** `1× HF rtx-pro-6000` (`$2.75/h`), **`14m` timeout = `$0.6417` verified hard cap** (expected `~6–7 min` = **`~$0.30` actual**).
- **Mandatory Stop Rule:** Proceed to Stage 1 **ONLY IF** Condition B achieves **`>= +6.0 pp` (`>= +3/50`) strict accuracy rescue** AND **`<= 35%` post-closure truncation rate** on at least one budget point. If forced closure still yields `< +4 pp` rescue, **STOP immediately** and report the clean negative/diagnostic finding from Stage 0 + Wave 1 smoke without spending `$2.50+`!

### Stage 1 — Full 4-Model Sweep (Conditional on Passing Stage 0 Stop Rule)
- **Models (4):** `H3-QAT-4`, `Google Official W4 QAT`, `W4-4`, `Stock BF16` on all `150` `dev_math` items (seed 0) across the Stage-0-validated budgets (e.g. `B_total ∈ {2048, 4096}` with `reserve = 512`, and `1024` only if Stage 0's concise-answer prompt unlocked it!).
- **Throughput & Verified Hard Cap Derivation (grounded in live `rb_smoke_run1` + `eval80_run1` speeds on `rtx-pro-6000`):**
  - Model load + startup per model: `~2.9 min` × 4 = `~11.6 min` (incl. `W4-4` fast pack/load `+3 min` = `~14.6 min`).
  - `150` prompts × 2 budgets × 2 conditions = `600` generations/model at `concurrency = 32` (`~3,500–5,000 tok/s`, avg `~2,000` tok/gen = `~1.2M` tokens/model): `~4.5–6.0 min/model` × 4 = `~20–24 min`.
  - **Expected wall time:** `~35–39 min` -> **`~$1.60–$1.79` actual HF** (for 2 budgets) or `~48–55 min` -> **`~$2.20–$2.52` actual HF** (for 3 budgets).
  - **Verified Hard Cap (NOT the `$2.52` estimate!):** Split safely into **two `38m` HF `rtx-pro-6000` jobs** (2 models/job = `76m` total timeout -> **`$3.4833` verified worst-case hard cap** for 3 budgets; OR **two `30m` jobs = `$2.7500` verified worst-case hard cap** for 2 budgets)!
  - **Combined Stage 0 + Stage 1 Verified Hard Cap:** **`$0.64 + $2.75 = $3.39` (2 budgets)** or **`$0.64 + $3.48 = $4.12` (3 budgets)** — MUST be explicitly reconciled against remaining HF dev balance alongside G0 (`$4.70` verified cap) before any Wave 2 launch!
