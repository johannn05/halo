# EdgeThink P0.1 — Real Baseten Verified Solver Pilot Report (20 Tasks, 4 Conditions)

**Job:** HF `rtx-pro-6000` (`6b1877796c8590431152a1d6`, `769 s`, **`$0.5874` HF** <= `$1.25` cap) + **Real native Linux `BasetenSandbox`** (`3` microVM sessions total: 1 canary + 1 per tool arm, `161.79 s` total wall lifetime, **`$0.0105` conservative 8-GiB/vCPU upper bound** <= `$2.00` Baseten cap; `network_isolated: false` explicitly disclosed).  
**Task Set:** Frozen `artifacts/verified_solver/pilot_20_tasks.jsonl` (`3a318ffa...`, 20 tasks from `pilot2_candidates.jsonl`: `13` STEM [`6` chem, `5` phys, `2` eng] + `7` math; strictly disjoint from `eval_80` and `G1 v4`; ZERO hidden golds uploaded).  
**Matched Protocol:** Identical user problem text, native Gemma-4 chat template (`enable_thinking=True`), `temperature=1.0, top_p=0.95, top_k=64`, per-task seeds `9,400,000..9,400,019`, matched total generated token budget across all turns (`4,096` STEM / `6,144` math), `max_tool_calls_per_task=4`, `per_call_timeout_seconds=10.0`, fixed trusted 5-tool JSON-dispatch runner (zero model-authored code execution), local grading strictly outside the loop via `wave_g_verify.verify_answer_v2` on the clean final turn (`extract_gradable_final_turn`).

---

## 1. Live Baseten Sandbox Canary Verification

Before serving any model, the live job verified native Linux `BasetenSandbox` (`baseten/base-image:latest`, `cpu=1`, `idle_ttl=2m`):
- `arithmetic("exp(15000 / (8.314 * 298))")` -> **`425.9468`** (`ok: true`, `2.71 s` incl. microVM boot)
- `unit_conversion(25.0, "C", "K")` -> **`298.15 K`** (`ok: true`, `0.28 s` warm)
- `matrix_ops("det", [[3, 8], [4, 6]])` -> **`-14.0`** (`ok: true`, `0.26 s` warm)
- Security refusal `arithmetic("__import__('os').system('id')")` -> **`disallowed_operation`** (`ok: false`, `0.34 s`)
- All 3 microVM sessions closed cleanly in `finally:` blocks (`0` leaked sandboxes).

---

## 2. Four-Condition Pilot Results (`logs/verified_solver/p01_pilot20_summary.json`)

| Metric | `H3-QAT-4` No Tools | `H3-QAT-4` + Baseten Tools | `Google W4 QAT` No Tools | `Google W4 QAT` + Baseten Tools |
|---|---:|---:|---:|---:|
| **Accuracy (overall, `n=20`)** | **8/20 (40.0%)** | **10/20 (50.0%, `+10.0 pp`)** | **12/20 (60.0%)** | **12/20 (60.0%, `0.0 pp`)** |
| STEM (`n=13`: 6 chem / 5 phys / 2 eng) | 7/13 (3/4/0) | 8/13 (3/4/1) | 10/13 (4/4/2) | 10/13 (4/4/2) |
| Math (`n=7`) | 1/7 | 2/7 | 2/7 | 2/7 |
| **Rescues / Regressions (paired)** | — | **+3 rescues / -1 regression** | — | **+2 rescues / -2 regressions** |
| Total / Mean generated tokens | 50,438 / 2,521.9 | 48,224 / 2,411.2 | 49,135 / 2,456.8 | 50,204 / 2,510.2 |
| **Tokens / Correct** | **6,304.8** | **4,822.4 (`-23.5%`)** | **4,094.6** | **4,183.7 (`+2.2%`)** |
| Condition Wall GPU Seconds (`c=4`) | 90.56 s | 80.75 s (`-10.8%`) | 104.57 s | 92.67 s (`-11.4%`) |
| **Wall GPU Seconds / Correct** | **11.32 s** | **8.07 s (`-28.7%`)** | **8.71 s** | **7.72 s (`-11.4%`)** |
| Task Latency Median / p90 | 12.84 s / 29.41 s | 12.82 s / 21.40 s | 13.84 s / 33.51 s | 11.87 s / 30.66 s |
| Baseten Sandbox Wall Lifetime | 0.0 s | 72.33 s (1 session) | 0.0 s | 85.95 s (1 session) |
| **Provider Cost / Correct (HF + Baseten 8-GiB upper)** | **`$0.00865`** | **`$0.00664` (`-23.2%`)** | **`$0.00666`** | **`$0.00637` (`-4.4%`)** |
| Total Tool Calls / Tasks Calling Tools | 0 / 0 | 10 / 8 tasks | 0 / 0 | 15 / 10 tasks |
| **Tool-Call Validity Rate** | — | **100.0% (10/10)** | — | **100.0% (15/15)** |
| **Execution Success Rate** | — | **100.0% (10/10)** | — | **80.0% (12/15; 3 `validation_error`)** |
| **Returned-Result Utilization Rate** | — | **100.0% (10/10)** | — | **91.7% (11/12)** |
| Unnecessary Calls (task right w/o tools) / Unused OK | — | 3 / 0 | — | 6 / 1 |
| Missed Opportunities (wrong w/ 0 tool calls) | — | 5 | — | 5 |
| Tools Called Breakdown | — | `arithmetic`: 10 (all others: 0) | — | `arithmetic`: 15 (all others: 0) |

**Headline Finding:** Adding real bounded Baseten tools to `H3-QAT-4` improved pilot accuracy from `8/20` to `10/20` (`+10.0 pp`), cut tokens/correct by `23.5%`, GPU-seconds/correct by `28.7%`, and provider cost/correct by `23.2%` (`$0.00664` vs Google W4 QAT no-tools `$0.00666` at half the model size!). However, honest trace inspection shows only **1 of H3-QAT-4's 3 rescues** (`afdc8e49249d`: `ln(1.6)/ln(5) = 0.2920 -> A`) was directly driven by a tool call (the other 2 rescues, `2eb824250e6b` and `d981696f1a6f`, made `0` tool calls and reflect `T=1.0` sampling variance from the system turn). Conversely, **both of Google W4 QAT's rescues** were genuine tool-driven rescues (`6df638275998`: `5000/(146*86400) = 3.964e-4`; `43ae1cd8c4d8` hard math: `121*12*263 = 381876`, rescuing a 6,144-token budget timeout down to 4,095 tokens -> `263`), completely offset by 1 radian/degree tool regression (`2b2d5103b676`) and 1 zero-call budget regression (`c03d25b9a4b0`).

---

## 3. Authentic Failure Taxonomy (8 Categories, Manual + Programmatic Trace Audit)

| Failure Category | `H3-QAT-4` + Tools (`10` failures) | `Google W4 QAT` + Tools (`8` failures) | Concrete Trace Evidence |
|---|---:|---:|---|
| 1. **Problem formulation** | 3 | 1 | `dc5b4fd9e61f` (both models derived wrong RRDE equation `4*Id/(Id+Ir/N)=4.76` instead of `3.45`, verified accurately by tool); `43ae1cd8c4d8` (`H3-QAT-4` factored `2783` wrongly as `11^2*23` instead of `11^2*263`); `caa6179c908d` (`H3-QAT-4` got `77.5°` vs `25°`). |
| 2. **Tool selection** | 3 | 3 | **100% of all 25 calls were `arithmetic`** (`0` calls to `unit_conversion`, `solve_equation`, `matrix_ops`, `statistics`). `H3-QAT-4` on `626f68c4b153` skipped `unit_conversion` and dropped `10^-6` mL->m³ (`1.36e5 m/s` vs `0.136 m/s`); both models made 0 tool calls on 5 failed tasks each (`094abf425e44`, `d981696f1a6f`, `caa6179c908d`, `774794b69a52`, `c03d25b9a4b0`). |
| 3. **Arguments** | 0 | 2 | `Google W4 QAT` on `2b2d5103b676` passed degrees `cos(150)` into radian `math.cos` -> `-30.08` (direct regression from `-46.13` no-tools!). On `413fff6993a0`, `Google W4 QAT` passed multi-line Python variable assignments (`kBT = ...; print(...)`) into `arithmetic` 3 times (`validation_error`) before self-correcting on call #4. |
| 4. **Excessive pre-tool reasoning** | (contributing factor on 4 tasks) | (contributing factor on 4 tasks) | Mean tokens before first tool call: **`763` tok (`H3-QAT-4`)**, **`1,132` tok (`Google W4 QAT`)** (up to `1,633`, `1,694`, `1,860`, `3,103` tokens!). Both models mentally grind before verifying late. |
| 5. **Infrastructure** | **0** | **0** | `0/80` vLLM HTTP errors; `0/25` Baseten sandbox infra or timeout errors; `0.25–0.45 s` warm call latency. |
| 6. **Result interpretation** | 0 | 0 | `10/10` (`100%`) H3-QAT-4 and `11/12` (`91.7%`) Google W4 QAT successful outputs were explicitly used (`413fff6993a0` hit 4096-token budget before citing call #4). |
| 7. **Final reasoning / formatting** | 2 | 0 | `H3-QAT-4` on `2b2d5103b676` (regression): tool returned exact **`-46.136`**, model then intentionally flipped sign to `+46.1` in prose! On `9ed4b876ec39`: tool returned exact `0.13` (= Option D), model boxed `\boxed{0.130}` instead of MCQ letter `\boxed{D}`. |
| 8. **Budget exhaustion** | 2 | 2 | `H3-QAT-4`: `413fff6993a0` (`4,096t`, 0 calls), `c03d25b9a4b0` (`6,144t`, 0 calls). `Google W4 QAT`: `774794b69a52` (`6,144t`, 0 calls), `c03d25b9a4b0` (`6,144t`, 0 calls, regression from `5,460t` no-tools). (`413fff6993a0` also exhausted 4,096t after 3 argument errors.) |

---

## 4. Inference-Scaffolding Defects vs Trainable Weaknesses

- **Zero-cost Inference-Scaffolding Fixes (fix BEFORE any expansion or training):**
  1. **Multi-turn final-turn grading (`extract_gradable_final_turn`)** — already fixed & regression-tested (`test_verified_solver.py`).
  2. **Explicit `arithmetic` schema guidance:** state `"Single math expression only (no variable assignments, newlines, or print); sin/cos/tan take RADIANS (use pi/180 for degrees)"` + add optional `sind`/`cosd`/`tand` helpers -> directly eliminates BOTH of Google W4 QAT's argument failures (`cos(150)` regression + 3 multi-line script errors on `413fff6993a0`).
  3. **Duplicate-call cache/hint:** avoid wasting a tool slot when a model repeats the exact same `(tool, arguments)` call (occurred 3 times across the 20 tasks).
  4. **MCQ answer format instruction:** when `answer_type == "mcq"`, state `"Put the single option letter (A, B, C, or D) inside \\boxed{}"` (fixes `H3-QAT-4` boxing `0.130` instead of `D` on `9ed4b876ec39`).
- **Genuinely Trainable Behavioral Weaknesses (residual after scaffolding fixes):**
  1. Complete avoidance of `unit_conversion`, `solve_equation`, `matrix_ops`, and `statistics` (`0/25` calls).
  2. Late tool invocation (`763–1,132` tokens of mental calculation before calling a tool).
  3. Upstream problem formulation / equation setup errors (`dc5b4fd9e61f`, `43ae1cd8c4d8`).

---

## 5. Costed Six-Condition 80-Task Independent Expansion Plan (`eval_80`, Not Launched)

Using frozen `artifacts/verified_solver/eval_80_tasks.jsonl` (`dac95ed9...`, 80 items from `validation_160_v2.jsonl`: `40` math, `20` chemistry, `17` physics, `3` engineering; strictly disjoint from `pilot_20`), after applying the 4 zero-cost scaffolding fixes above:

| Arm (2 conditions each: `no_tools` + `with_tools`) | Model Source | Est. Load + Startup | Est. 80×2 Eval Wall (`c=8`) | Est. HF Cost (`$2.75/h`) | Est. Baseten Cost (8-GiB upper) |
|---|---|---:|---:|---:|---:|
| 1–2. **H3-QAT-4** (`no_tools`, `with_tools`) | `johannn05/edgethink-h3-qat-4-fallback` | 3.3 min | 6.5 min | `$0.45` | `$0.015` |
| 3–4. **Google Official W4 QAT** (`no_tools`, `with_tools`) | `google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa` | 3.0 min | 7.2 min | `$0.47` | `$0.017` |
| 5–6. **Stock BF16** (`no_tools`, `with_tools`) | `google/gemma-4-E4B-it@4ecc2ba6` | 3.5 min | 8.0 min | `$0.53` | `$0.017` |
| **Total (6 conditions, 480 runs, 2× `rtx-pro-6000` jobs or 1× `45m` job)** | **3 models × 2 tool states** | **~10 min** | **~22 min** | **`$1.45` est. (`$2.10` cap)** | **`$0.05` est. (`$0.25` cap)** |

---

## 6. Recommendation on Narrow Sandbox-Grounded Training Tomorrow

**Recommendation: DO NOT generate training trajectories or train a sandbox-grounded model tomorrow before running the scaffolding-fixed `eval_80` 6-condition evaluation.**
- Native tool-call validity is already **`100%` on both models** (`25/25`) and execution success is **`100%` on `H3-QAT-4`** (`10/10`), while the sharpest tool failures (`cos(150)` degrees, multi-line Python in `arithmetic`, duplicate calls, MCQ boxing) are zero-cost scaffolding issues.
- Training on Wednesday risks repeating G1 v4's retention regression (`-14 pp` `dev_math`, `-4.2 pp` `MMLU-Pro`) on the day of the internal flagship freeze without proven headroom beyond scaffolding fixes.
- **Trigger to reconsider:** Only pursue a narrow, heavily replay-protected sandbox-grounded intervention if the scaffolding-fixed 80-task evaluation demonstrates a large, statistically clear gap from late invocation / non-`arithmetic` tool avoidance AND after locking `H3-QAT-4` as the immutable flagship.
