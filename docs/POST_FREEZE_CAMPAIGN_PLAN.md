# EdgeThink — Post-Freeze Research Campaign Plan & CPDI Budget Reconciliation

> **Status:** Planning and reconciliation only (`$0` spent overnight). **No GPU job, training run, CPDI arm, RL job, or paid API call is authorized or launched.** Maintains the Wednesday, December 9 internal flagship model freeze ahead of the upstream December 13, 11:59 PM PT competition cutoff.

---

## 1. Current Available Balances & Protected Reserves (Unchanged Overnight)

| Account / Pool | Available Development Balance | Protected / Final-Val Reserves (DO NOT TOUCH FOR RESEARCH) | Notes |
|---|---:|---:|---|
| **Hugging Face Jobs** | **~\$14.57** | **\$20.00** protected reserve + **\$16.00** final-validation allocation | Primary platform for Wave G, frozen evals, RTX PRO 6000 inference |
| **Modal** | **~\$8.81** | **\$30.00** protected reserve + **\$9.00** final-validation allocation | B200 confirmation, Volume master copies (`\$0.15–\$0.25`), fallback H200 |
| **Baseten Sandboxes** | **~\$100.00** | — | Verified `12/12` smoke; `\$0.0655/vCPU-h + \$0.0211/GiB-h` (non-network-isolated) |
| **Baseten Model APIs** | **~\$99.44** | — | Not used for training targets or eval teachers |
| **Personal Funds** | **\$0.00** authorized (`\$30.00` available only on explicit later owner authorization) | **\$30.00** preserved | Untouched |

---

## 2. Strict Priority Order (Post-Freeze Dec 9 -> Dec 13)

| Priority | Workstream | Script / Spec Ready? | Funding Pool | Estimated Cost | Hard Rule |
|---:|---|---|---|---|---|
| **1** | **Mandatory Final Flagship Validation** (Sealed MATH-500 `500` + AIME 2024–2026 `90`, 3 seeds, flagship vs Google W4 QAT vs Stock BF16 [+ optional W4-4], B200 parity if G1) | `configs/edgethink/final_evaluation_manifest.json` | **Final-Val Allocation** (`\$16` HF + `\$9` Modal) | **\$4.50–\$5.50 HF** (+ `\$0.97` Modal if G1) | **NON-NEGOTIABLE.** Must never be compromised by any lower-priority research axis. Owner executes sealed data. |
| **2** | **Reproducibility, Release & Submission Package** (Public HF flagship + dataset cards, `SHA256SUMS`, clean-clone `run.command` check, trajectory trufflehog scan, writeup, X post) | `docs/REPRODUCIBILITY_CHECKLIST.md` | HF dev (`\$0`–`\$0.45` clean-clone verify) | **\$0.00–\$0.45 HF** | **NON-NEGOTIABLE.** Required for prize eligibility (`AGENTS.md`). |
| **3** | **Verified Solver** (Bounded computational tool harness + matched no-tool baseline; smoke 16 tasks + full 150 tasks x 3–5 comparators) | `scripts/edgethink/verified_solver.py`, `configs/edgethink/verified_solver_eval.json` | HF dev + Baseten Sandboxes | Smoke: **\$0.53 HF + \$0.02 Baseten**; Full 3-arm: **\$3.25 HF + \$0.25 Baseten** (5-arm: `\$4.97 HF + \$0.40 Baseten`) | High leverage: directly exercises Baseten Sandboxes partner platform while keeping gold hidden and tool ops strictly allowlisted. |
| **4** | **Predictive Information Compression** (Tracks A raw-text NLL/bpt/bpb, B conditional worked solutions `H3-Affine-4 -> H3-QAT-4 -> G1`, C two-part MDL break-even) | `scripts/edgethink/predictive_compression.py`, `configs/edgethink/predictive_compression_spec.json` | HF dev | **\$1.40–\$1.68 HF** (5–6 models via vLLM `prompt_logprobs=1`) | Very high information-per-dollar; anchors *"Where the Bits Go"* thesis. |
| **5** | **Reasoning-Budget Closure** (`--reasoning-parser gemma4`, matched Condition A hard cutoff vs Condition B explicit `<channel\|>` closure at `B = 1024, 2048, 4096`) | `scripts/edgethink/reasoning_budget_eval.py`, `configs/edgethink/reasoning_budget_spec.json` | HF dev | Smoke gate: **\$0.40 HF**; Seed-0 4-model sweep: **\$2.52 HF** (**\$2.92 total**) | Gated strictly on 16-prompt live smoke confirming endpoint parity. |
| **6** | **Constrained-Memory Serving Comparison** (5-model matched `16 / 12 / 8 GiB` allocation-constrained sweep separating disk bytes, load GiB, actual peak MiB, KV capacity, concurrency, OOMs) | `scripts/edgethink/constrained_memory_eval.py`, `configs/edgethink/constrained_memory_spec.json` | HF dev | **\$1.45 HF** | Never claims physical 8 GB GPU fit without physical 8 GB hardware test. |
| **7** | **Conditional CPDI** (Protocol A W3 residual isolation; Protocol B packed-only adaptation) | `configs/edgethink/cpdi_feasibility.json`, `logs/cpdi_feasibility/costs.json` | **DEFERRED** (exceeds dev balance) | Protocol A: **\$13.05** base / **\$15.48** gated; Protocol B: **\$13.41** / **\$19.61**; Combined: **\$22.44** / **\$30.26** | **DEFERRED.** Do NOT run if it compromises Priorities 1–2 or crowds out Priorities 3–6. |

---

## 3. Scenario Budget Feasibility Against Remaining Development Funds

### Scenario 1 — Outcome A (H3-QAT-4 Remains Flagship; Wave G-Curated Not Run)
- **HF dev available:** `\$14.57` (Modal dev `\$8.81`, Baseten Sandboxes `\$100.00`).
- **Priorities 1–2:** Funded from Final-Val Allocation (`\$4.50 HF` of `\$16.00`) + `\$0.45 HF` dev clean-clone verify -> **`\$14.12` HF dev remaining**.
- **All four research axes (Priorities 3 + 4 + 5 + 6):**
  - P3 Verified Solver (smoke + 3 primary comparators): `\$3.78 HF + \$0.27 Baseten`
  - P4 Predictive Compression (5 models): `\$1.40 HF`
  - P5 Reasoning Budgets (smoke + 4 models seed 0): `\$2.92 HF`
  - P6 Constrained-Memory Serving (5 models): `\$1.45 HF`
  - **Total Priorities 3–6:** **`\$9.55` HF + `\$0.27` Baseten** -> **FITS COMPLETELY** inside `\$14.12` HF dev with **`\$4.57` HF dev** and **`\$8.81` Modal dev** still unspent!

### Scenario 2 — Outcome B Without G0 (Wave G-Curated Proposal 1 `\$4.01` + Proposal 2 `\$1.18` = `\$5.19` HF expected)
- **HF dev remaining after Wave G + clean-clone verify (`\$0.45`):** `\$14.57 - \$5.19 - \$0.45` = **`\$8.93` HF dev** (+ `\$8.56` Modal dev after `\$0.25` Volume copy).
- **Recommended allocation:**
  - P3 Verified Solver (smoke `\$0.53` + 3-model eval `\$3.25`): `\$3.78 HF + \$0.27 Baseten`
  - P4 Predictive Compression (6 models incl. G1): `\$1.68 HF`
  - P6 Constrained-Memory Serving (5–6 models): `\$1.45 HF`
  - P5 Reasoning Budgets smoke (`\$0.40`) + 2-model flagship vs Google W4 QAT sweep (`\$1.26`): `\$1.66 HF`
  - **Total:** **`\$8.57` HF + `\$0.27` Baseten** -> fits cleanly inside `\$8.93` HF dev!

### Scenario 3 — Outcome B With Matched G0 v3 (`\$4.01 + \$1.18 + \$3.52` = `\$8.71` HF expected)
- **HF dev remaining after G1 + seeds + G0 + clean-clone verify (`\$0.45`):** `\$14.57 - \$8.71 - \$0.45` = **`\$5.41` HF dev** (+ `\$8.31` Modal dev).
- **Recommended allocation:**
  - P4 Predictive Compression (6 models incl. G1): `\$1.68 HF`
  - P6 Constrained-Memory Serving: `\$1.45 HF`
  - P3 Verified Solver smoke (`\$0.53`) + seed-0 3-model matched eval (`\$1.25`): `\$1.78 HF + \$0.10 Baseten`
  - P5 Reasoning Budgets smoke (`\$0.40`): `\$0.40 HF`
  - **Total:** **`\$5.31` HF + `\$0.10` Baseten** -> fits inside `\$5.41` HF dev!

---

## 4. Explicit CPDI Reconciliation Verdict

From `logs/cpdi_feasibility/costs.json`:
- **Protocol A (W3 residual isolation):** `\$13.05` base / `\$15.48` with gated confirmation
- **Protocol B (fully packed-only adaptation):** `\$13.41` base / `\$19.61` with gated confirmation
- **Combined A + B:** `\$22.44` base / `\$30.26` with gated confirmation

**Reconciliation finding:**
1. Combined A + B (`\$22.44–\$30.26`) exceeds the entire HF dev balance (`\$14.57`) by `\$7.87–\$15.69` and cannot be funded without tapping either protected reserves (prohibited) or explicit personal funding (`\$30.00`).
2. Even **Protocol A alone (`\$13.05–\$15.48`)** consumes `90%–106%` of the entire HF dev balance, making it mutually exclusive with Wave G-Curated (`\$4.01–\$8.71`) and Priorities 3–6 (`\$9.55`).
3. **Recommendation:** Keep **CPDI (and RL) formally DEFERRED** for post-competition follow-up (or strictly contingent on explicit owner authorization of personal funds *after* Priorities 1–2 are locked and verified). Preserve `configs/edgethink/cpdi_feasibility.json` and `logs/cpdi_feasibility/parity.json` as completed, reproducible mechanistic feasibility groundwork.
