# EdgeThink Wave 1 — Six-Condition Verified Solver `eval_80` Report & Trace Audit

**Execution:** HF `rtx-pro-6000` (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`), job `6b1891ae126924c4c851c54f` (`edgethink-w1-solver-eval80-run1`), wall time **`24m 32s` (`1,472 s`)** -> **`$1.1244` actual HF spend** (`<= $2.10` cap) + **`$0.0254` actual conservative 8-GiB/vCPU Baseten ceiling** (`390.86 s` total sandbox wall across 3 arms + `~15 s` canary = `406 s`, `<= $0.25` cap).  
**Frozen Spec:** `configs/edgethink/eval80_verified_solver_spec.json` (frozen BEFORE accessing outcomes).  
**Frozen Evaluation Set:** `artifacts/verified_solver/eval_80_tasks.jsonl` (`dac95ed9...`, `80` independent non-sealed items disjoint from `pilot_20` and `G1 v4`: `40` math, `20` chemistry [`9` MCQ / `11` numeric], `17` physics [`11` MCQ / `6` numeric], `3` engineering [`3` MCQ]; hidden golds strictly local in `eval_80_hidden_items.jsonl`, never uploaded).  
**Summary JSON:** `logs/verified_solver/w1_eval80_summary.json`

---

## 1. Scaffolding v2 Changes Applied & Verified

All five identified P0.1 scaffolding improvements were frozen prior to launch, with shared formatting applied identically across `no_tools` and `with_tools`:
1. **Explicit radians/degrees guidance & helpers:** Added `sind`, `cosd`, `tand`, `radians`, `degrees` to `verified_solver.py::_SAFE_FUNCS` and documented radians vs degrees in `TOOL_SCHEMAS["arithmetic"]` and `TOOL_SYSTEM_INSTRUCTION`. Result: **`0` radians/degrees mistakes across all `104` executed tool calls** (and `H3-QAT-4` actively used `sind(45)`!).
2. **Single-expression arithmetic documentation:** Explicitly prohibited multi-line scripts, variable assignments, semicolons, and `print`. Result: **`0` multi-line script errors across all 3 models** (eliminating P0.1's `Google W4 QAT` multi-line failure class).
3. **Duplicate-call deduplication:** Per-task `(tool, canonical_args)` cache avoids redundant Baseten calls and preserves execution budget. Result: intercepted **`4` exact duplicates** (`3` `Stock BF16`, `1` `Google W4 QAT`, `0` `H3-QAT-4`).
4. **Shared MCQ letter-boxing:** Applied identical `Put only the single option letter (A, B, C, or D) in \boxed{}.` instruction to BOTH `no_tools` and `with_tools`.
5. **Clean final-turn grading:** Verified single-channel `extract_gradable_final_turn` into local `wave_g_verify.verify_answer_v2`.
6. **Live Native Linux Baseten Canary:** **PASSED** (`4/4` checks incl. security refusal of `__import__('os')`, `network_isolated: false`, fixed trusted JSON-dispatch runner only).

---

## 2. Six-Condition Headline Results (`eval_80`, Matched Seeds & Budgets)

| Condition | Strict Accuracy `[95% Wilson CI]` | Math (`40`) | Chem (`20`) | Phys (`17`) | Eng (`3`) | Mean In Tok (Init / Sum) | Mean Gen Tok | Gen Tok / Correct | Wall GPU-s (s / Cor) | Lat Med / P90 (s) | Baseten SB Wall (s) | Total Provider Cost / Correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H3-QAT-4` (`no_tools`)** | `36/80` (**`45.00%`**) `[34.6, 55.9]` | `14/40` | `8/20` | `12/17` | `2/3` | `198.5 / 198.5` | `2,939.7` | `6,532.7` | `123.0` (`3.42`) | `18.6 / 42.6` | `0.0` | `$0.00261` |
| **`H3-QAT-4` (`with_tools`)** | `38/80` (**`47.50%`**) `[36.9, 58.3]` | `16/40` | `10/20` | `10/17` | `2/3` | `884.5 / 1,815.2` | `2,793.7` | **`5,881.4`** | `105.3` (**`2.77`**) | **`17.4 / 37.0`** | `103.0` (`0.44s/task`) | **`$0.00229`** |
| **`Google W4 QAT` (`no_tools`)** | `31/80` (`38.75%`) `[28.8, 49.7]` | `11/40` | `9/20` | `9/17` | `2/3` | `198.5 / 198.5` | `3,194.8` | `8,244.7` | `153.5` (`4.95`) | `27.2 / 49.6` | `0.0` | `$0.00378` |
| **`Google W4 QAT` (`with_tools`)** | `24/80` (**`30.00%`**) `[21.1, 40.8]` | `12/40` | `5/20` | `5/17` | `2/3` | `884.5 / 2,395.7` | `3,105.5` | `10,351.8` | `141.9` (`5.91`) | `23.1 / 43.8` | `117.6` (`0.25s/task`) | `$0.00483` |
| **`Stock BF16` (`no_tools`)** | `43/80` (**`53.75%`**) `[42.9, 64.3]` | `15/40` | `15/20` | `10/17` | `3/3` | `198.5 / 198.5` | `2,883.0` | `5,363.7` | `186.6` (`4.34`) | `28.0 / 67.4` | `0.0` | `$0.00331` |
| **`Stock BF16` (`with_tools`)** | `41/80` (`51.25%`) `[40.5, 61.9]` | `15/40` | `11/20` | `12/17` | `3/3` | `884.5 / 2,623.9` | `2,920.5` | `5,698.5` | `175.0` (`4.27`) | `28.5 / 66.1` | `170.2` (`0.37s/task`) | `$0.00353` |

*(Condition-level GPU cost uses measured wall GPU-s at `$2.75/h`; Baseten cost uses conservative 8 GiB/vCPU ceiling `$0.2343/h` over sandbox lifetime: `$0.0067` H3, `$0.0077` Google W4, `$0.0111` Stock BF16 — `< 8%` of GPU cost.)*

---

## 3. Paired Contrasts (`5,000` Bootstrap Resamples) & Causal Attribution Split

### 3A. Within-Model Paired `with_tools - no_tools` (Strict Separation of Direct Tool Rescues vs Zero-Call Variance)

| Model | `no_tools -> with_tools` | Total Δ `[95% paired CI]` | Total Rescues (**Direct Tool / Zero-Call**) | Total Regressions (**With Tool / Zero-Call**) | **Net Direct Tool Δ** |
|---|---:|---:|---:|---:|---:|
| **`H3-QAT-4`** | `36 -> 38` | `+2.50 pp` `[-6.25, +11.25]` | `8` (**`1` direct ok / `7` zero-call**) | `6` (**`1` with tool / `5` zero-call**) | **`0`** (`+1 - 1`) |
| **`Google W4 QAT`** | `31 -> 24` | `-8.75 pp` `[-18.75, +1.25]` | `5` (**`1` direct ok / `4` zero-call**) | `12` (**`7` with tool / `5` zero-call**) | **`-6`** (`+1 - 7`) |
| **`Stock BF16`** | `43 -> 41` | `-2.50 pp` `[-11.25, +6.25]` | `6` (**`3` direct ok / `3` zero-call**) | `8` (**`5` with tool / `3` zero-call**) | **`-2`** (`+3 - 5`) |

> **Honest Attribution Disclosure:** Do **NOT** attribute `H3-QAT-4`'s `+2.50 pp` (`36 -> 38`) overall shift to Baseten computation. Seven of its eight rescues (`7/8`) and five of its six regressions (`5/6`) occurred on tasks with **zero tool calls**, reflecting prompt/system-prefix sampling variance at `temperature=1.0`. Net directly tool-assisted accuracy delta is **`0`** for `H3-QAT-4`, **`-2`** for `Stock BF16`, and **`-6`** for `Google Official W4 QAT`. However, `H3-QAT-4` (`with_tools`) did achieve the lowest cost/correct (`$0.00229`), lowest GPU-s/correct (`2.77 s`), and lowest median latency (`17.4 s`) of all six conditions.

### 3B. Cross-Model Paired Contrasts (Where the Genuine Significant Signal Lies!)

| Cross-Model Paired Contrast | Mode | Δ Correct | Δ pp `[95% paired bootstrap CI]` | Statistical Interpretation |
|---|---|---:|---:|---|
| **`H3-QAT-4` − `Google W4 QAT`** | `no_tools` | `+5` | `+6.25 pp` `[-2.50, +16.25]` | Descriptive advantage for `H3-QAT-4` (`45.0%` vs `38.8%`) |
| **`H3-QAT-4` − `Google W4 QAT`** | **`with_tools`** | **`+14`** | **`+17.50 pp` `[+6.25, +28.75]`** | **Statistically significant advantage (CI strictly `> 0`)!** |
| **`H3-QAT-4` − `Stock BF16`** | `no_tools` | `-7` | `-8.75 pp` `[-17.50, 0.00]` | BF16 advantage on zero-tool STEM/chemistry |
| **`H3-QAT-4` − `Stock BF16`** | **`with_tools`** | **`-3`** | **`-3.75 pp` `[-15.00, +6.25]`** | **Closes within `3.75 pp` of BF16 at `2.7x` smaller size & `1.54x` lower cost/correct!** |
| **`Google W4 QAT` − `Stock BF16`** | `no_tools` | `-12` | `-15.00 pp` `[-26.25, -5.00]` | Significant degradation vs Stock BF16 |
| **`Google W4 QAT` − `Stock BF16`** | **`with_tools`** | **`-17`** | **`-21.25 pp` `[-32.50, -11.25]`** | **Severe quantization-induced tool-use collapse!** |

---

## 4. Tool Reliability, Latency, Diversity & Semantic Trace Audit

| Tool Metric (`with_tools`, `n = 80`) | `H3-QAT-4` | `Google W4 QAT` | `Stock BF16` |
|---|---:|---:|---:|
| Total calls (`tasks_using_tools` / `duplicate_cached`) | `34` (`29` / `0`) | `47` (`33` / `1`) | `53` (`39` / `3`) |
| **Schema validity rate** | **`100.0%` (`34/34`)** | **`48.9%` (`23/47`)** | `94.3%` (`50/53`) |
| **Execution success rate** | **`97.1%` (`33/34`)** | **`46.8%` (`22/47`)** | `92.5%` (`49/53`) |
| **Returned-result fidelity (use rate on OK calls)** | `90.9%` (`30/33`) | `86.4%` (`19/22`) | **`95.9%` (`47/49`)** |
| **1st-call latency median / mean (s)** | **`4.76 / 6.99`** | `9.53 / 11.56` | `13.27 / 14.69` |
| **Pre-tool reasoning tokens median / mean** | **`740 / 1,025.7`** | `1,215 / 1,443.7` | `1,226 / 1,339.7` |
| Unnecessary calls (on tasks solved in `no_tools`) | `17` | `24` | `29` |
| Unused successful calls | `3` | `3` | `2` |
| Missed opportunities (wrong tasks with `0` calls) | `29` | `34` | `22` |
| **Tool diversity (`unique_tools` / counts)** | `1` (`arithmetic: 34`) | `3` (`arith: 21, solve_eq: 1, matrix: 1`) | `2` (`arith: 49, solve_eq: 1`) |
| Semantic trivial short expressions (`<= 10` chars) | `8/33` (`24.2%`) | `7/22` (`31.8%`) | `11/49` (`22.4%`) |
| Radians/degrees errors | **`0`** | **`0`** | **`0`** |
| Non-OK breakdown | `1` `validation_error` (unmatched `)`) | **`24` `schema_error`** + `1` `validation_error` | `3` `schema_error` + `1` `validation_error` |

### Root-Cause Diagnosis of `Google Official W4 QAT`'s Tool Collapse
Inspecting the `24` `schema_error` calls reveals a single systematic quantization failure: **`Google Official W4 QAT` repeatedly omits Gemma-4's `<|"|>...<|"|>` string delimiters** (e.g., emitting `call:arithmetic{expression:6.135*pi}` instead of `call:arithmetic{expression:<|"|>6.135*pi<|"|>}`), causing `51.1%` of its tool calls to fail parsing! By contrast, **`H3-QAT-4`** (which retained BFCL tool-calling replay during Wave D QAT) emitted **`34/34` (`100.0%`)** strictly valid native Gemma-4 tool calls — even outperforming `Stock BF16` (`94.3%`, `3` dropped-delimiter errors)!

### Representative Trajectories
1. **Direct Tool Rescue (`H3-QAT-4`, `nemotron_science_mcq/8ea8727d`, Chemistry MCQ, `gold=A`):** Called `arithmetic("0.62 - (-0.18) - 1.90") -> -1.10` in turn 0 (`740` pre-tool tokens), matched option A cleanly, and emitted `\boxed{A}`.
2. **Direct Tool Rescue + Deduplication (`Stock BF16`, `nemotron_science_rqa/22a236dd`, Chemistry numeric, `gold=-1.8e39 V/m^2`):** Executed two multi-constant scientific-notation steps (`((1.602176634e-19)^2 * 2.86e-31)/(6.62607015e-34)` -> `1.108e-35`, then `-20000 / 1.108e-35` -> `-1.805e39`); deduplication cleanly cached two repeated retries and preserved correctness.
3. **Single Tool-Call Regression (`H3-QAT-4`, `openr1_math/f568e6cc`, Math, `gold=4`):** Executed `arithmetic("6 * (2/3)") -> 4.0` cleanly, but in turn 1 misselected the alternative case (`a=1` -> `\boxed{6}`) and broke channel formatting (`not_thinking_compliant`).
4. **Google W4 QAT Tool Failure (`nemotron_science_mcq/170104e3`, Physics MCQ, `gold=C`):** Twice emitted unquoted expressions causing `schema_error`, drifted into wrong option `A` (correct `C` without tools); on `2ecc173d` (`gold=48`), obtained `48.0` from `arithmetic` and then omitted `\boxed{}`.

---

## 5. Adaptive Inference vs. Sandbox-Grounded Training Assessment

**Recommendation: Do NOT launch sandbox-grounded training before the Wednesday Dec 9 freeze.**
1. **`H3-QAT-4` ALREADY solved the tool-syntax quantization problem:** `100.0%` schema validity (`34/34`), `97.1%` execution success (`33/34`), and `90.9%` result fidelity (`30/33`) — beating `Google Official W4 QAT` by **`+17.50 pp`** (`[+6.25, +28.75]`) under real Baseten execution.
2. **The remaining bottlenecks are inference-policy problems, not syntax deficits:**
   - **Under-diversified tool invocation:** `H3-QAT-4` called only `arithmetic` (`34/34`), ignoring `solve_equation`, `unit_conversion`, `matrix_ops`, and `statistics`, while spending `~1,026` pre-tool tokens and making `17` unnecessary calls on easy items (`20/5`, `6*(2/3)`).
   - **Zero-call variance:** Adding a `686`-token tool-declaration system block shifts trajectory distributions even when no tool is called (`7` zero-call rescues vs `5` zero-call regressions).
3. **Highest-ROI Next Step (Post-Freeze / Inference Scaffolding, Not Risky Pre-Freeze SFT):** Selective/adaptive tool routing (only injecting tool declarations on computation-heavy numeric/STEM prompts, or invoking Baseten as a post-draft numerical verifier) — avoiding the supervision-distribution regression risk observed in G1 v4!
