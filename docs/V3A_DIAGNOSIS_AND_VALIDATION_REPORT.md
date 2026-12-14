# V3-A Targeted Deterministic Verifier Diagnosis & Fresh Validation Report

> **Immutability & Versioning:** Frozen `H3-QAT-4` (`83f8829e...`), frozen V2 verifier/runner/grader modules (`verified_solver.py`, `_BASETEN_FIXED_RUNNER 8ba2ecdc...`, `edgethink_live_runner.py`, `edgethink_eval_suite.py`, `wave_g_verify.py`, `evaluation/parsing.py`), frozen B1-R v2 policies (`ef7feea9...`, `042ae411...`), and all historical `Final-300` results/deployment gates (`recommended_for_deployment: false`) remain byte-for-byte untouched (verified by `tests/edgethink/test_final300_freeze_and_safeguards.py`).
> **Scope Disclosure:** Fresh instances from targeted existing families establish **targeted-family generalization**, NOT independent broad-domain generalization. Zero observed false confirmations in a finite sample (`n=80` targeted / `120` total) is **not** proof of perfect verifier correctness.

---

## 1. Stage A — CPU-Only Root-Cause Diagnosis

Owner-side Final-300 verifier diagnostics (`final300_owner_verifier_and_trigger_diagnostics.json`) showed **100% of false final confirmations across all three models** concentrated in two deterministic verifier rules inside `scripts/edgethink/edgethink_live_runner.py` (while `verified_solver.py` / `_BASETEN_FIXED_RUNNER` executed arithmetic accurately):

1. **Strong Acid / Strong Base Mixture pH (`fin_ph_strong_acid_base_mix::arithmetic`)** — H3 BV `6` / DV `22`, Google W4 BV `1` / DV `13`, BF16 BV `4` / DV `14`:
   - **Root Cause (`edgethink_live_runner.py:1185`):** Hardcoded inflated tolerance `_rel_or_abs_close(val, ref, rel_tol=0.015, abs_tol=0.03)` — the only rule in V2 loosening both relative (`1.5%` vs `1.0%` grader) and absolute (`0.03` vs `0.005` 2dp half-ULP / `0.01 * |gold|` grader) bounds. On acidic mixtures (`~92%` of generator draws, median `pH ≈ 0.96`), V2 accepted `±0.030` (`2×–6×` wider than the grader's `±0.005..0.017`); on basic mixtures (`pH ≈ 12.5`), V2 accepted `±0.188` vs `±0.125`. Mental `log10` approximations routinely fell in `(grader_tol, 0.03]` and were falsely confirmed as `final_answer_sufficient`, stopping escalation at `K=1`.
   - **Additional Boundary & Applicability Defects:** `edgethink_live_runner.py:1179-1182` crashed with `log10(0)` (`error`) at exact equivalence (`V_a M_a = V_b M_b`, true `pH = 7.00`); `_PH_HCL_NAOH_RE` did not check whether the prompt asked for `pH` vs `pOH` (causing false falsifications on `pOH` prompts), ignored non-25°C / non-$10^{-14}$ $K_w$ or diprotic/weak chemistry, and stripped units destructively via `_parse_numeric_candidate`.
2. **Arithmetic / Geometric / Arithmetico-Geometric Series (`fin_arith_geom_series::arithmetic`)** — H3 BV `1` / DV `1`:
   - **Root Cause (`edgethink_live_runner.py:1041`):** Applied a `1e-3` (`0.1%`) relative tolerance to an **exact-integer** math family (`answers_match` requires exact integer equality, zero tolerance). Because `91.1%` of generator instances exceed `1,000` (median `53,256`, max `5.27 × 10^8`), any wrong integer off by `±1` up to `±527,322` was falsely confirmed as `final_answer_sufficient`.
   - **Additional Boundary & Applicability Defects:** `1 <= n <= 100` permitted IEEE-754 float64 precision overflow (`|r|^n > 2^{52}`), skipped `r = 1`, failed to reject modular-remainder/infinite-series prompts (causing false falsifications on modular sums), and matched only `(ak + (-b))` nested parens.
3. **Documented Ohm's Law & Arrhenius Discrepancies (Tested via Independent Fixtures — Intentionally Out of Patch Scope):**
   - Both `cal_ohms_series_parallel` (`V=14, R1=113, R2=24, R3=73`, exact `0.10682 A`, rounded gold `0.107 A`, candidate `0.108 A`: `0.935% <= 1%` vs rounded gold, `1.093% > 1%` vs exact) and `fin_arrhenius_rate_ratio` (H3 DV `1`, BF16 DV `1` false falsifications: `1.00%` vs rounded gold vs `> 1.0%` vs unrounded `exp(...)`, plus `_parse_numeric_candidate` stripping `e` in `1.2695e2`) stem from comparing against unrounded `ref` at the `1%` rounding edge rather than false confirmations. Both are verified by independent analytical regression fixtures in `tests/edgethink/test_verifier_v3.py::test_documented_ohms_law_and_arrhenius_discrepancy_fixtures`, and per narrow-scope discipline V3-A delegates both families identically to V2.

---

## 2. Stage B — Narrowly Scoped V3-A Implementation (`scripts/edgethink/verifier_v3.py`)

- **Zero changes to frozen V2 or `_BASETEN_FIXED_RUNNER` (`8ba2ecdc...`):** Reuses frozen bounded `ToolExecutor` (`arithmetic` tool only; zero arbitrary code execution) and delegates all unaffected families identically to V2.
- **pH Mixture Rule (`v3a_ph_strong_acid_base_mix`):** Exact water-autoionization charge balance `[H+] = (c_net + sqrt(c_net^2 + 4e-14)) / 2` (handles equivalence `pH=7.00` and ultra-dilute mixtures smoothly); supports `HCl/HBr/HI/HNO3/HClO4` + `NaOH/KOH/LiOH` in either order and `mL`/`L` units; explicit applicability guards returning `inconclusive` for `pOH`, weak/diprotic chemistry, non-25°C / non-`1e-14` $K_w$, or multi-part prompts; unit-aware parsing via `wave_g_verify.answer_quantities`; prompt-rounding-aware 3-zone soundness (`confirmed` only inside `min(0.05, max(half_ulp, 0.0095*|ref|))` against both `ref` and `round(ref, dp)`, `falsified` only outside `max(half_ulp, 0.01*|ref|)` against both, `inconclusive` in the narrow boundary sliver).
- **Series Rule (`v3a_*_series_exact`):** Zero-tolerance exact integer equality via strict integer/`Fraction` parsing (rejecting non-integers and digit-mangled text); IEEE-754 representability guard (`< 2^52`, else `inconclusive`); explicit guards returning `inconclusive` for infinite/modular/multi-part series; supports arithmetico-geometric (`r=0, 1` included, `+`/`-` signs), pure arithmetic, and pure geometric finite series.
- **CPU Regression Verification (`tests/edgethink/test_verifier_v3.py`):** `15/15` tests passed alongside `test_live_conditional_runner.py` and `test_final300_freeze_and_safeguards.py` (`100%` accurate-answer coverage across 40 fresh pH + 40 fresh series fixtures, `0` false confirmations, `0` false falsifications, bit-identical parity on all unaffected `Cal-72` families).

---

## 3. Stage C — Fresh Independent 120-Item Validation Results

- **Frozen Pre-Inference Manifest:** `configs/edgethink/v3a_validation_freeze_manifest.json` (`SHA-256 816709d2...`), preregistered seed `20261211300`, constructed strictly outside Git (`..\edgethink_v3a_validation\`, `v3a_inference_blind.jsonl` SHA `1452eb84...`, `v3a_owner_gold.jsonl` SHA `66e25d4d...`, `0` overlap across `1,645` screened public dev/eval texts). Procedural isolation disclosure: gold was generated programmatically outside Git, never inspected or printed, and only the blind file entered HF Jobs.
- **Execution Provenance & Settled Cost (`--attempts 1`, zero retries, live `BasetenSandbox` with immediate teardown between V2 and V3 replays on identical `K=3` candidate pools):**
  - **`H3-QAT-4`** (`6b1ba3367e960a4a63377e9a`, `rtx-pro-6000`, `621 s` running): **`$0.4744` HF** + **`$0.00353` Sandbox** (`586` live calls: `261` V2 + `325` V3-A; `0` budget-exceeded, `0` V3 errors).
  - **`Stock BF16`** (`6b1ba3387e960a4a63377ea0`, `rtx-pro-6000`, `709 s` running): **`$0.5416` HF** + **`$0.00335` Sandbox** (`548` live calls: `244` V2 + `304` V3-A; `0` budget-exceeded, `0` V3 errors).
  - **Combined V3-A Settled Spend:** **`$1.0160` HF** (`<= $8.00` hard cap) + **`$0.00688` Sandbox** (`<= $0.15` hard cap).

### Paired V2 vs. V3-A Results on Identical Candidate Pools (`n = 120` Fresh Items)

| Model & Slice | Standalone `K=1` | BV `V2` Acc | BV `V3-A` Acc (`+Resc/-Regr`) | Full-Pool False Conf `V2 -> V3-A` (Items; `V3` 95% U-Bound) | BV Active False Conf `V2 -> V3-A` (K1 Stops) | Full-Pool False Fals `V2 -> V3-A` | Full-Pool Errors `V2 -> V3-A` | Accurate-Cand Confirm Cov `V2 -> V3-A` | BV Unique Tokens `V2 -> V3-A` (Δ) |
|---|---:|---:|---:|---|---|---|---|---:|---|
| **H3 Overall (`120`)** | `84.17%` | `91.67%` | `91.67%` (`+0/-0`) | **`14/227 (7) -> 0/291 (0; <=3.39%)`** | **`5/83 (5 K1) -> 0/105 (0)`** | `9 -> 0` | `6 -> 0` | `69.61% -> 95.10%` | `391,038 -> 365,970` (**`-6.41%`**) |
| H3 Targeted (`80`) | `80.00%` | `88.75%` | `88.75%` (`+0/-0`) | **`14/116 (7) -> 0/180 (0; <=5.28%)`** | **`5/44 (5 K1) -> 0/66 (0)`** | `9 -> 0` | `6 -> 0` | `52.31% -> 92.31%` | `284,729 -> 259,661` (`-8.80%`) |
| — H3 pH Mix (`40`) | `80.00%` | `80.00%` | `80.00%` (`+0/-0`) | **`13/78 (6) -> 0/80 (0; <=11.57%)`** | **`5/28 (5 K1) -> 0/28 (0)`** | `6 -> 0` | `6 -> 0` | `70.65% -> 86.96%` | `89,510 -> 85,422` (`-4.57%`) |
| — H3 Series (`40`) | `80.00%` | `97.50%` | `97.50%` (`+0/-0`) | **`1/38 (1) -> 0/100 (0; <=9.25%)`** | `0/16 -> 0/38` | `3 -> 0` | `0 -> 0` | `35.92% -> 97.09%` | `195,219 -> 174,239` (`-10.75%`) |
| H3 Control (`40`) | `92.50%` | `97.50%` | `97.50%` (`+0/-0`) | `0/111 -> 0/111` | `0/39 -> 0/39` | `0 -> 0` | `0 -> 0` | `100.0% -> 100.0%` | `106,309 -> 106,309` (`0.00%`) |
| **BF16 Overall (`120`)** | `81.67%` | `94.17%` | **`96.67%` (`+3/-0`)** | **`9/225 (6) -> 0/291 (0; <=3.27%)`** | **`4/86 (3 K1) -> 0/110 (0)`** | `10 -> 0` | `6 -> 0` | `70.82% -> 95.41%` | `341,261 -> 313,429` (**`-8.16%`**) |
| BF16 Targeted (`80`) | `77.50%` | `91.25%` | **`95.00%` (`+3/-0`)** | **`9/118 (6) -> 0/184 (0; <=5.06%)`** | **`4/46 (3 K1) -> 0/70 (0)`** | `10 -> 0` | `6 -> 0` | `55.05% -> 92.93%` | `263,178 -> 235,346` (`-10.58%`) |
| — BF16 pH Mix (`40`) | `80.00%` | `87.50%` | **`90.00%` (`+1/-0`)** | **`9/76 (6) -> 0/84 (0; <=10.58%)`** | **`4/30 (3 K1) -> 0/32 (0)`** | `5 -> 0` | `6 -> 0` | `72.04% -> 90.32%` | `88,312 -> 87,774` (`-0.61%`) |
| — BF16 Series (`40`) | `75.00%` | `95.00%` | **`100.0%` (`+2/-0`)** | `0/42 -> 0/100 (0; <=9.25%)` | `0/16 -> 0/38` | `5 -> 0` | `0 -> 0` | `40.00% -> 95.24%` | `174,866 -> 147,572` (`-15.61%`) |
| BF16 Control (`40`) | `90.00%` | `100.0%` | `100.0%` (`+0/-0`) | `0/107 -> 0/107` | `0/40 -> 0/40` | `0 -> 0` | `0 -> 0` | `100.0% -> 100.0%` | `78,083 -> 78,083` (`0.00%`) |

### Paired Item-Level Bootstrap Uncertainty (`B = 5,000`, accounting for repeated candidates within items)
- **False-Confirmation Item Rate (`V3-A - V2`):**
  - `H3-QAT-4`: Overall `120` **`-5.83 pp [-10.00, -1.67]`** (`p = 0.0020`); Targeted `80` **`-8.75 pp [-15.00, -2.50]`** (`p = 0.0024`); pH `40` **`-15.00 pp [-27.50, -5.00]`** (`p = 0.0036`).
  - `Stock BF16`: Overall `120` **`-5.00 pp [-9.17, -1.67]`** (`p = 0.0048`); Targeted `80` **`-7.50 pp [-13.75, -2.50]`** (`p = 0.0040`); pH `40` **`-15.00 pp [-27.50, -5.00]`** (`p = 0.0024`).
- **Unique Generated Tokens per Item (`V3-A - V2`):**
  - `H3-QAT-4`: **`-208.9 tok/item [-391.4, -54.1]`** (`p = 0.0100`).
  - `Stock BF16`: **`-231.9 tok/item [-434.4, -54.2]`** (`p = 0.0068`).
- **Balanced-Verified Accuracy (`V3-A - V2`):**
  - `H3-QAT-4`: `0.00 pp [0.00, 0.00]` (`+0/-0`; on the `5` pH items where V2 falsely confirmed at K1, V3-A eliminated the false confirmations and escalated properly, but H3's `c1`/`c2` mental `log10` estimates remained outside 1% tolerance — an honest capability limit of calculator-free `log10` estimation!).
  - `Stock BF16`: `+2.50 pp [0.00, +5.83]` (`+3/-0` rescues, `p = 0.0988`; targeted `+3.75 pp [0.00, +8.75]`).

### Prespecified V3-A Promotion Gate Verdict
- **Result: `PROMOTED (5/5 PRESPECIFIED GATES PASSED ON BOTH H3-QAT-4 AND STOCK BF16)`** as a versioned V3-A verifier (`scripts/edgethink/verifier_v3.py`), while preserving frozen V2 (`edgethink_live_runner.py`, `verified_solver.py`) and all historical Final-300 recommendations untouched.
- **Explicit Non-Overclaiming Caveats:**
  1. Zero observed false confirmations (`0/291` H3, `0/291` BF16) gives a two-sided 95% exact Clopper-Pearson upper bound of `<= 3.39%` (H3 overall) / `<= 5.28%` (H3 targeted `n=80`) — NOT proof of 0% asymptotic error.
  2. Validation uses newly generated instances from the targeted problem families plus 40 unaffected template controls; it establishes **targeted-family generalization**, not broad-domain open-ended verification.
  3. Historical `Final-300` deployment recommendations (`recommended_for_deployment: false`) are **NOT** retroactively overturned.
