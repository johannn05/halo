# Wave 2 Forensic Audit — Google Official W4 QAT Tool-Schema Collapse (`pilot_20` → `eval_80`)

**Date:** 2026-12-09  
**Scope:** CPU-only forensic diagnosis of `google/gemma-4-E4B-it-QAT` (`google_w4_qat`) tool-schema validity dropping from **`100.0%` (`15/15`)** on `pilot_20` (`logs/verified_solver/p01_pilot20_summary.json`) to **`48.9%` (`23/47`, with `24` `schema_error`s)** on `eval_80` (`logs/verified_solver/w1_eval80_summary.json`).  
**Integrity Rule:** All frozen `pilot_20` and `eval_80` results remain untouched. The lenient-parser test below is strictly a separate diagnostic ablation.

---

## 1. Headline Findings (Root-Cause Decomposition)

The collapse from `100.0%` (`15/15`) to `48.9%` (`23/47`) is **NOT a parser bug, NOT a chat-template bug, and NOT a Wave 1 scaffolding regression**. Instead, it is the compounding interaction of three factors:

1. **Genuine Model-Generation Degradation Under Quantization (`Google Official W4 QAT`):** Under the **exact same** parser, Gemma-4 tool template, and Wave 1 scaffolding v2 on the exact same 80 tasks, **`H3-QAT-4` had `0/34` (`0.0%`) `schema_error`s (`100.0%` validity)** and **`Stock BF16` had `3/53` (`5.7%`, 2 tasks)** `schema_error`s. Only `Google Official W4 QAT` suffered a severe delimiter-emission breakdown (`24/47 = 51.1%` `schema_error`s across `11` tasks).
2. **Task-Distribution Shift (MCQ & Chemistry Expansion):** In `pilot_20`, MCQ tasks were only **`2/20` (`10.0%`)** of the suite. In `eval_80`, MCQ tasks expanded to **`23/80` (`28.8%`)** and chemistry to **`20/80` (`25.0%`)**. **`17/24` (`70.8%`)** of `Google Official W4 QAT`'s `schema_error`s occurred on **MCQ** items (`15/24 = 62.5%` in chemistry, `4` physics, `3` engineering, `2` math), where numerical sub-calculations inside long scientific stems caused the model to drop Gemma-4's required `<|"|>` string delimiters.
3. **Multi-Turn Retry Amplification (`11` tasks → `24` errors):** Of the `24` `schema_error`s, **`11` were first-attempt failures** and **`13` (`54.2%`) were retry-amplification failures** where the model received the parser's error message (`invalid_call_arguments_json`) and repeatedly re-emitted the same delimiter-free or syntax-broken call up to the per-task retry cap.

---

## 2. Exact Cross-Model & Cross-Suite Comparison (Frozen Results Preserved)

| Model & Suite | Correct | Total Calls | Schema Validity | `ok` | `validation_error` | `schema_error` | Tasks w/ `schema_error` | First-Attempt / Retry `schema_error` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `H3-QAT-4` (`pilot_20`, tools) | `10/20` | `10` | **`100.0%`** | `10` | `0` | `0` | `0` | `0 / 0` |
| `Google W4 QAT` (`pilot_20`, tools) | `12/20` | `15` | **`100.0%`** | `12` | `3` | `0` | `0` | `0 / 0` |
| `H3-QAT-4` (`eval_80`, tools) | `38/80` | `34` | **`100.0%`** | `33` | `1` | **`0`** | **`0`** | `0 / 0` |
| `Stock BF16` (`eval_80`, tools) | `41/80` | `53` | **`94.3%`** | `49` | `1` | `3` | `2` | `2 / 1` |
| **`Google W4 QAT` (`eval_80`, tools)** | **`24/80`** | **`47`** | **`48.9%`** | **`22`** | **`1`** | **`24`** | **`11`** | **`11 / 13`** |

*Note:* Why did `H3-QAT-4` stay at `100.0%` (`0/34` schema errors) while `Google Official W4 QAT` collapsed to `48.9%`? `H3-QAT-4` was trained with our mixed retention curriculum including BFCL Gemma-4 native `<|tool_call>call:name{key:<|"|>val<|"|>}<tool_call|>` tool-call supervision, whereas Google's published `W4A16` QAT checkpoint exhibits higher structural format drift (just as it exhibited severe `\boxed{}` formatting drift on `dev_math`: `39.6%` strict vs `58.9%` relaxed).

---

## 3. Exact Malformed-Call Taxonomy (`eval_80`)

Inspecting every `schema_error` block in `artifacts/verified_solver_23f/eval80_run1/google_w4_qat__with_tools.traces.jsonl`:

| Malformed Subtype | Count (`Google W4 QAT`) | Share | Representative Verbatim Emitted Call |
|---|---:|---:|---|
| **Missing all `<|"|>` string delimiters** | **`21 / 24`** | `87.5%` | `call:arithmetic{expression:6.135*pi}`, `call:arithmetic{expression:-(0.85 - 0.45)}`, `call:arithmetic{expression: (0.20)^(-1/3)}` |
| **JSON double quotes + stray LaTeX `$`** | **`3 / 24`** | `12.5%` | `call:arithmetic{expression:"(sqrt(3)/2) * 15.9459^2 * 7.1723"$}` (fails BOTH Gemma-4 and standard JSON parsers!) |

On `Stock BF16`, all `3/3` `schema_error`s were `missing_all_string_delimiters` (e.g., `call:arithmetic{expression:(0.02 / 22.4) * 0.80 * 10000}`).

### Domain & Answer-Type Concentration (`Google W4 QAT`, `24` `schema_error`s)
- **By domain:** Chemistry `15` (`62.5%`), Physics `4` (`16.7%`), Engineering `3` (`12.5%`), Math `2` (`8.3%`).
- **By answer type:** MCQ `17` (`70.8%`), Numeric `5` (`20.8%`), Math `2` (`8.3%`).

---

## 4. Separate Diagnostic Ablation — Lenient Single-Key Arithmetic Parser (Frozen Results Unchanged)

To isolate **pure delimiter omission** from **broken expression payloads**, we replayed all `24` `Google W4 QAT` and `3` `Stock BF16` `schema_error` calls offline against `LocalBoundedToolExecutor` under a hypothetical lenient regex `^call:arithmetic\{expression:(.*)\}$`:

- **`Stock BF16` (`3` schema errors):** **`3/3` (`100%`)** execute cleanly when unquoted `expression:` is accepted.
- **`Google Official W4 QAT` (`24` schema errors):**
  - **`12/24` (`50.0%`)** execute cleanly under lenient unquoted parsing.
  - **`12/24` (`50.0%`) STILL FAIL** even after unquoted extraction:
    - `7/24`: `disallowed_operation` (`only numeric constants are allowed` — unstripped quotes/symbols/units inside expression)
    - `3/24`: `validation_error` (`invalid syntax`, including stray trailing `$`)
    - `1/24`: `validation_error` (`unterminated string literal`)
    - `1/24`: `disallowed_operation` (`disallowed function: pow`)

**Conclusion of diagnostic ablation:** Even with an unrealistically permissive parser (which is NOT applied to frozen `eval_80` scores), half of `Google W4 QAT`'s malformed calls remain syntactically or semantically broken. The primary defect is genuine generation-format fragility in `Google W4 QAT`, amplified by MCQ chemistry stems and multi-turn retries.

---

## 5. Generated-Token Savings vs. Cumulative Input-Token Expansion (Why Continuous Tools Hurt Total I/O Efficiency)

A critical distinction from `eval_80` (`logs/verified_solver/w1_eval80_summary.json`):

| Model & Condition | Correct (`n=80`) | Mean Gen Tokens | Mean Initial Prompt Tokens | Mean Cumulative Input Tokens | Gen Tokens / Correct | **Total I/O Tokens / Correct** |
|---|---:|---:|---:|---:|---:|---:|
| `H3-QAT-4` (no tools) | `36/80` (`45.0%`) | `2,939.7` | `198.5` | `198.5` | `6,532.7` | **`6,973.8`** |
| `H3-QAT-4` (with tools) | `38/80` (`47.5%`) | `2,793.7` (`-146.0`) | `884.5` (`+686.0`) | **`1,815.2` (`9.14x`)** | `5,881.4` | **`9,702.8` (`+39.1%`)** |
| `Google W4 QAT` (no tools) | `31/80` (`38.8%`) | `3,194.8` | `198.5` | `198.5` | `8,244.7` | **`8,757.0`** |
| `Google W4 QAT` (with tools) | `24/80` (`30.0%`) | `3,105.5` (`-89.3`) | `884.5` (`+686.0`) | **`2,395.7` (`12.07x`)** | `10,351.8` | **`18,337.3` (`+109.4%`)** |
| `Stock BF16` (no tools) | `43/80` (`53.8%`) | `2,883.0` | `198.5` | `198.5` | `5,363.7` | **`5,733.0`** |
| `Stock BF16` (with tools) | `41/80` (`51.2%`) | `2,920.5` (`+37.5`) | `884.5` (`+686.0`) | **`2,623.9` (`13.22x`)** | `5,698.5` | **`10,818.4` (`+88.7%`)** |

**Key Architectural Implication for EdgeThink Adaptive Compute (EAC):**
- Exposing a `686`-token tool schema on EVERY prompt and replaying the full growing thought transcript across turns expands cumulative input tokens **`9.1x`–`13.2x`** (`198.5 → 1,815.2` on `H3-QAT-4`), driving total I/O tokens per correct answer UP by **`+39.1%`** on `H3-QAT-4` despite `-146` generated tokens saved per task.
- This directly motivates **controller-level selective Baseten verification** (invoked ONLY on escalated `K=3` disagreements whose problem statements admit final-answer constraint checks) rather than continuous tool schemas injected on every single-shot turn!
