# Wave 2 Audit — Authoritative `ft-gemma` Competition Requirements, EAC Eligibility & Remaining Submission Blockers

**Date:** 2026-12-09  
**Verified Against:** `halo/competition:README.md`, `halo/competition:competition/submission.yaml`, and `AGENTS.md` (fetched from `whitecircle/halo` `competition` branch).  
**Base Commit:** `e4048dd7cbbfbc71dacf58281fa0f9063675af9f` (ancestor verified).  
**Cutoff:** **Sunday, December 13, 2026, 11:59 PM PT** (`Dec 14, 7:59 AM UTC`).  
**Internal Flagship Freeze:** **Wednesday, December 9, 2026, evening EST.** `final_review` remains **`false`**.

---

## 1. Authoritative `ft-gemma` Post-Training Track Requirements

Verified directly from `halo/competition:README.md` and `competition/submission.yaml`:

1. **Primary `ft-gemma` Objective:** Post-train a Gemma model with Halo 1.3.0 so it gets measurably better at something useful (here: native mixed-precision majority-INT3 `H3-QAT-4` Gemma 4 E4B achieving strong reasoning/tool/instruction retention at `5.51 GiB` serialized / `5.97 GiB` loaded memory and `1.74x`–`1.82x` BF16 serving throughput).
2. **Judge Reruns & Fresh-Item Testing:**
   - `finetune.eval_command`: *"ONE command that scores a model. We run it on the base model and on yours, 3 seeds."*
   - `run.command`: One command reproducible from a clean checkout on the public Halo image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`), single node, zero tokens (`HF_TOKEN` unset), zero `pip install` changes, `--report_to=none`, writing outputs strictly outside the repository tree (`/tmp/...`).
   - *"Your training data must not overlap your eval: the judges check for duplicates and test on fresh items."*
   - All training code, configs, data generation/reconstruction scripts, full training dataset, non-sealed eval data, and final model checkpoint must be **public** before the cutoff, with HF model and dataset cards stating they are for the **White Circle Halo Competition**.
3. **Best-Use Partner Tracks (`partner_tracks: [modal, baseten]`):**
   - *"A project of either kind can also win a best-use prize from a partner. If your project uses Modal, Baseten, ... list them in `partner_tracks` in the manifest and in the 'Platforms used' section of your writeup, with what ran there and how much. A submission that does not use Halo cannot win."*

---

## 2. Eligibility of Adaptive Controllers (EAC) & Mandatory Metric Separation

**Question:** Can an EdgeThink Adaptive Compute (EAC) controller enter `ft-gemma` or replace standalone checkpoint scores?

**Authoritative Answer & Strict Rule:**
1. **Standalone Checkpoint Metrics MUST Remain Primary and Strictly Separate (`ft-gemma`):**
   - `finetune.eval_command` is rerun by judges on BOTH the base model (`google/gemma-4-E4B-it`) and our trained checkpoint (`H3-QAT-4`) for 3 seeds, and judges test checkpoints on fresh items.
   - Therefore, our primary `ft-gemma` `result.*` metrics, `finetune.eval_command`, and sealed `MATH-500` + `AIME 2024–2026` benchmark tables MUST evaluate the **standalone single-shot checkpoint** (`H3-QAT-4` vs `Stock BF16` and `Google Official W4 QAT`) with matched inference parameters and **zero adaptive controller inflation**.
2. **Where EAC Belongs (Companion Inference-Time Research & Baseten Best-Use Track):**
   - An EAC controller + selective `BasetenSandbox` verifier is **fully eligible** as:
     - (a) A **clearly separated, matched system-level evaluation** ("Buying Test-Time Compute With Weight Bits") where **every baseline (`Stock BF16`, `Google Official W4 QAT`, `H3-QAT-4`) gets the exact same adaptive controller & verification opportunity** on fresh independent tasks, compared against measured GPU-seconds, USD, latency, and VRAM!
     - (b) A centerpiece of the **`baseten` Best-Use partner track** (controller-level selective verification in `BasetenSandbox` without leaking gold answers or executing arbitrary model-written code), documented in `partner.used` and the writeup's `"Platforms used"` section.
   - **Never conflate the two:** Never submit EAC K=3 scores as standalone `H3-QAT-4` single-shot scores, and never tune any EAC threshold or verifier heuristic on sealed evaluation outcomes!

---

## 3. Remaining Submission Blockers & Readiness Checklist (Updated Post-Wave-2)

| # | Requirement / Blocker | Current Status | Owner / Agent Action & Timing |
|---|---|---|---|
| 1 | **Formal flagship weight freeze** | Ready for Dec 9 evening EST | Freeze `H3-QAT-4` (`83f8829e...`, `5,914,469,108` B) unless owner clears & runs G0 and it passes multi-seed confirmation. |
| 2 | **Sealed 3-seed standalone eval (`MATH-500` + `AIME 2024–2026`)** | Pending (post-freeze, owner-only) | Execute Thursday Dec 10 using dedicated `$16` HF final-validation reserve; never tuned on or accessed by agents. |
| 3 | **Public HF checkpoint release** | Blocked on freeze | Publish final flagship packed checkpoint as a **public** HF repo with White Circle Halo Competition + Gemma Terms of Use model card and exact SHA-256. |
| 4 | **Public HF training & non-sealed eval datasets** | Blocked on freeze + owner signoff | Publish full training dataset (`shortest_natural_sft`) + non-sealed eval sets publicly with dataset cards, Gemma/Tulu-3/Hermes/DeepScaleR/NVIDIA CC BY 4.0 attributions, and quarantined NuminaMath exclusion preserved. |
| 5 | **Credential-free clean-checkout reproduction (`run.command` & `finetune.eval_command`)** | Smoke PASSED (authenticated); clean public check pending | Run `scripts/edgethink/reproduce_eval.py` from a fresh git clone inside `halo:vllm-0.32.0-1.3.0` with `HF_TOKEN` unset (`<= 30 min` setup/smoke, `<= 2h/seed` full eval) once items 3–4 are public. |
| 6 | **Agent trajectories sanitization (`trufflehog`)** | Pending pre-submission | Gather only this submission's agent sessions, run `docker run --rm -v "$PWD:/pwd" trufflesecurity/trufflehog:latest filesystem /pwd/trajectories`, redact any findings, compress, upload to public HF if `> 10 MB`. |
| 7 | **Public writeup (HF Space / Lovable) + X post (`finetune.post`)** | Pending final numbers | Publish open writeup with method, standalone vs EAC separated results, reproduce command, third-party materials, `Team lead: @johannn05`, and `"Platforms used"` (Modal + Baseten); link in X post. |
| 8 | **Manifest YAML validation & public fork push** | `final_review: false` | Validate exact key/type schema vs `halo/competition:competition/submission.yaml`, confirm `builds_on` with owner, push to `public` fork ONLY on explicit owner authorization before Dec 13, 11:59 PM PT. |
