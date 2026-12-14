# EdgeThink Wave 1 — Reproduction Harness, Submission Readiness & Final-Validation Reserve Estimate

**Date:** 2026-12-08  
**Track:** `ft-gemma` (Best-Use Partner Tracks: `modal`, `baseten`)  
**Base Model:** `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`  
**Protected Immutable Fallback:** `H3-QAT-4` (`johannn05/edgethink-h3-qat-4-fallback`, `5,914,469,108` B, SHA-256 `83f8829e...`)  
**Formal Flagship Freeze:** Wednesday, Dec 9 evening EST (upstream competition cutoff: Dec 13, 11:59 PM PT / Dec 14, 7:59 AM UTC). `final_review` remains **`false`**; zero public publishing performed.

---

## 1. Reproduction Harness (`scripts/edgethink/reproduce_eval.py`) & Live Smoke Verification

Implemented `scripts/edgethink/reproduce_eval.py` (570 lines, stdlib + packages pre-installed in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, zero additional pip packages, zero protected upstream modifications):
- **Serving modes:** Supports BOTH external `VLLM_SERVER_URL` (auto-discovers `/v1/models`, zero second server spawned) AND automatic local `vllm serve` (with `--reasoning-parser gemma4`, clean `finally:` shutdown).
- **Compliance guards:** Enforces `--report_to=none` (refuses external logging), refuses any `--out-dir` resolved inside the repository tree (defaults to `/tmp/edgethink_eval_out`), refuses reading from sealed `reference/`, supports single-model (`--model`) and side-by-side (`--base-model` / `--trained-model`), and grades deterministically locally via `evaluation/parsing.py` (SymPy backend) and `wave_g_verify.py`.
- **CPU tests:** `tests/edgethink/test_reproduce_eval.py` (`4/4` passed: local HTTP mock server for `VLLM_SERVER_URL`, local `vllm serve` spawn/teardown, repo-tree/sealed/`--report_to` guards, smoke bundle cap check).

### Live End-to-End Smoke Results (`6b1898986c8590431152d87f`, `rtx-pro-6000`, `5m 51s`, `$0.2681` HF <= `$0.60` cap)

| Smoke Mode | Server Mode Verified | Items (`dev_math`, non-sealed) | `max_tokens` | Output Dir | Startup / Eval Wall (s) | Strict SymPy Correct | Repo Untouched |
|---|---|---:|---:|---|---:|---:|---|
| **Mode A** (`VLLM_SERVER_URL` unset) | `local_vllm_serve` (`:8010`) | `8/8` gradable | `2,048` | `/tmp/edgethink_smoke_local` | `184.1 s` / `21.1 s` | `3/8` (`37.5%`) | **YES (`0` files)** |
| **Mode B** (`VLLM_SERVER_URL=:8011`) | `external_vllm_server_url` (`edgethink-ext`) | `4/4` gradable | `2,048` | `/tmp/edgethink_smoke_external` | `0.0 s` / `10.3 s` | `2/4` (`50.0%`) | **YES (`0` files)** |

> **Strict Scope Distinction (Smoke Verification vs. Complete Clean-Checkout Reproduction):**
> - **Verified today (Wave 1 live smoke):** End-to-end execution of `reproduce_eval.py` inside unmodified `halo:vllm-0.32.0-1.3.0` on `H3-QAT-4` across BOTH local `vllm serve` and external `VLLM_SERVER_URL` using an **authenticated private HF repo** (`johannn05/edgethink-h3-qat-4-fallback`) and a staged 8-item non-sealed `dev_math` slice.
> - **NOT YET VERIFIED (blocked until post-freeze public publishing):** Complete **credential-free clean-checkout reproduction** from the public fork (`HF_TOKEN` unset, fresh clone, downloading public HF checkpoint + public HF eval dataset) AND verification of `run.command` on both `base_commit` and final submission commit within the 30-minute judge budget.

---

## 2. Remaining Submission Blockers & Public Artifact Dependencies

| # | Blocker / Dependency | Severity | Action Required & Timing |
|---|---|---|---|
| 1 | **Final flagship selection & freeze** | HIGH | Freeze `H3-QAT-4` (or an authorized multi-seed-confirmed successor) on Wednesday Dec 9 evening EST. |
| 2 | **Sealed 3-seed final math evaluation (`MATH-500` + `AIME 2024–2026`)** | HIGH | Owner-only execution after Dec 9 freeze using dedicated `$16` HF final-validation allocation; never inspected/launched by agents. |
| 3 | **Public HuggingFace checkpoint** | HIGH | Publish final flagship packed checkpoint (`5.91 GB`) as a **public** HF model repo with model card naming the **White Circle Halo Competition** and exact SHA-256. |
| 4 | **Public HuggingFace training & non-sealed eval datasets** | HIGH | Publish full training dataset (`shortest_natural_sft`, see eligibility audit below) and non-sealed eval JSONLs publicly with dataset cards naming the **White Circle Halo Competition**. |
| 5 | **Credential-free clean-checkout `reproduce_eval.py` verification** | HIGH | Run `run.command` and `finetune.eval_command` from a fresh clone with `HF_TOKEN` unset inside `halo:vllm-0.32.0-1.3.0` (`<= 30 min` budget) after Items 3–4 are public. |
| 6 | **Public writeup (HF Space or Lovable) + X post (`finetune.post`)** | HIGH | Publish open writeup (covering method, results, reproduce command, third-party materials, `Team lead: @johannn05`, and `"Platforms used"` for Modal & Baseten) and link it in X post. |
| 7 | **Agent trajectories sanitization (`trufflehog`)** | MEDIUM | Collect only this submission's agent sessions, scan with `docker run --rm -v "$PWD:/pwd" trufflesecurity/trufflehog:latest filesystem /pwd/trajectories`, redact any findings, `tar -czf`, and upload to public HF repo if `> 10 MB`. |
| 8 | **Final manifest completion & public fork push** | HIGH | Populate `result.*`, `run.command`, `finetune.*`, `writeup`, `trajectories`, `artifacts`, confirm `builds_on` with owner, verify YAML schema parity vs `halo/competition`, push to public fork with `final_review: true` ONLY on owner authorization before Dec 13, 11:59 PM PT. |

---

## 3. Dataset Redistribution Eligibility & Attribution Audit

| Dataset / Source Component | Role in EdgeThink | License / Terms | Public Redistribution Status |
|---|---|---|---|
| **Google `google/gemma-4-E4B-it`** | Base model + local vLLM teacher for `shortest_natural_sft` | Gemma Terms of Use | **PERMITTED WITH NOTICE:** Model & dataset cards must include Gemma Terms of Use attribution & notice that outputs derive from Gemma-4. |
| **AllenAI Tulu-3 prompts** | General QA / instruction-following prompt subset | ODC-BY / Apache-2.0 | **ELIGIBLE:** Retain upstream attribution & license notice. |
| **NousResearch Hermes prompts** | Tool-calling / chat prompt subset | Apache-2.0 | **ELIGIBLE:** Retain upstream attribution & license notice. |
| **DeepScaleR (`agentica-org/DeepScaleR-Preview-Dataset`)** | Math problem prompts (`shortest_natural_sft` + `dev_math`) | MIT (upstream repo; mixed historical contest problem provenance) | **ELIGIBLE WITH PROVENANCE CAVEAT:** Preserve upstream MIT citation and historical contest-problem provenance disclosure (consistent with owner-approved standard). |
| **NVIDIA `Nemotron-Science-v1`** | Non-sealed `validation_160_v2`, `pilot_20`, `eval_80` STEM eval tasks (NOT in `H3-QAT-4` training!) | **CC BY 4.0** | **ELIGIBLE WITH ATTRIBUTION:** Preserve required NVIDIA CC BY 4.0 attribution wording; note owner approval is not independent legal certification. |
| **NuminaMath human solutions** | Quarantined during Wave G review | Mixed/uncertain upstream terms | **EXCLUDED (QUARANTINED):** Never included in `H3-QAT-4` training or public release. |
| **Baseten Model API outputs** | Strictly prohibited in training | Baseten API ToS | **EXCLUDED (`0` rows):** Baseten was used **exclusively** for `BasetenSandbox` deterministic bounded math/matrix/unit execution during Verified Solver evaluation, never for teacher text generation. |

---

## 4. Trajectory Sanitization Protocol (Pre-Submission Gate)

1. Gather ONLY sessions belonging to this Halo Competition submission (`Antigravity` / any other coding agent sessions used).
2. Run `trufflehog` (not in Halo image; run via Docker on host):
   ```bash
   docker run --rm -v "$PWD:/pwd" trufflesecurity/trufflehog:latest filesystem /pwd/trajectories
   ```
3. Redact every verified or unverified credential/token/key/URL match (including any `HF_TOKEN`, `BASETEN_API_KEY`, `MODAL_TOKEN_SECRET`, GitHub PATs, or private paths), and re-scan until zero findings remain.
4. Compress (`tar -czf trajectories.tar.gz trajectories/`). If `> 10 MB`, upload to a public HF repository and place its `https://huggingface.co/...` URL in `competition/submission.yaml::trajectories` (never commit `> 10 MB` files to git).

---

## 5. Itemized Final-Validation Campaign Cost Estimate (Dedicated Reserves: `$16.00` HF / `$9.00` Modal)

All items below are reserved strictly for **post-freeze final validation** (zero spend in Wave 1):

| Final-Validation Item | Hardware & Pricing | Timeout Hard Cap | Expected Wall | Expected Cost | Reserve Source |
|---|---|---:|---:|---:|---|
| 1. **Sealed Final Math (`MATH-500` + `AIME 2024–2026` = `590` × 3 seeds = `1,770` completions/model) — Flagship `H3-QAT-4`** (owner-executed) | HF `rtx-pro-6000` (`$2.75/h`) | `60m` = **`$2.75`** | `~35m` | **`$1.60`** | `$16` HF final-val |
| 2. **Sealed Final Math (3 seeds) — `Stock BF16`** (owner-executed) | HF `rtx-pro-6000` (`$2.75/h`) | `75m` = **`$3.44`** | `~45m` | **`$2.06`** | `$16` HF final-val |
| 3. **Sealed Final Math (3 seeds) — `Google Official W4 QAT`** (owner-executed) | HF `rtx-pro-6000` (`$2.75/h`) | `65m` = **`$2.98`** | `~40m` | **`$1.83`** | `$16` HF final-val |
| 4. **Sealed Final Math (3 seeds) — `W4-4` ablation** (optional, owner-executed) | HF `rtx-pro-6000` (`$2.75/h`) | `60m` = **`$2.75`** | `~35m` | **`$1.60`** | `$16` HF final-val |
| 5. **Clean-checkout credential-free reproduction check (`run.command` + `finetune.eval_command`, 3 seeds on public repos)** | HF `rtx-pro-6000` (`$2.75/h`) | `30m` = **`$1.38`** | `~15m` | **`$0.69`** | `$16` HF final-val |
| 6. **Final serving latency/throughput confirmation or backup seed on Modal (`H100`/`A100` contingency)** | Modal (`~$3.95/h` H100) | **`$4.00`** | `~25m` | **`~$1.65`** | `$9` Modal final-val |
| **Total (All 4 sealed models + clean repro + Modal contingency)** | **HF + Modal** | **HF `$13.30` / Modal `$4.00`** | — | **HF `$7.78` / Modal `$1.65`** | **Leaves `$2.70` HF worst-case / `$8.22` expected headroom & `$5.00+` Modal headroom!** |
