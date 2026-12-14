# EdgeThink P0.4C — CPU Reproduction, Submission & Forced Reasoning-Budget Audit

**Audit Date:** 2026-12-08 (HEAD `5d417504`, CPU-only, `$0.00` compute)  
**Scope:** Competition submission readiness (`competition/submission.yaml`, `competition/SUBMISSION.md`, `final_evaluation_manifest.json`), upstream `halo/competition` drift check, credential-free reproducibility audit, and forced reasoning-budget (`1024/2048/4096`) readiness.

---

## 1. Upstream Rules & Repository Compliance Audit

| Check | Result | Measured Evidence |
|---|---|---|
| `base_commit` ancestry | **PASS** | `e4048dd7cbbfbc71dacf58281fa0f9063675af9f` is ancestor of both `halo/competition` (`FETCH_HEAD`) and `HEAD` (`5d417504`). |
| Upstream `halo/competition` tip diff | **DISCLOSED** | Official cutoff moved from Dec 10 CET to **Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC)** (`AGENTS.md`, `README.md`, `competition/submission.yaml` comment only). Internal flagship freeze remains **Wednesday, Dec 9 evening EST**. Dec 7 bugfixes (`#436–#443`) and Muse reference rows do not affect Gemma-4 post-training; merging is NOT required. |
| `submission.yaml` schema parity vs tip | **PASS** | `0` missing keys, `0` extra keys vs `FETCH_HEAD:competition/submission.yaml`; `schema: 1`; `final_review: false`; `track: "ft-gemma"`; `extra: {model: "google/gemma-4-E4B-it"}`. |
| Protected upstream paths untouched | **PASS** | Zero modifications since `base_commit` to `AGENTS.md`, `CLAUDE.md`, `.github/sensitive-paths`, `.gitignore`, `pyproject.toml`, `uv.lock`, `halo/`, `scripts/training/`. (`quantization/ste.py` and `quantization/fixed_clip.py` are EdgeThink additions, locked against further changes.) |
| Repo size & hygiene (`gate12_probe.py check-env`) | **PASS (13/13 repo checks)** | Largest changed file `docs/RUN_LOG.md` (`788 KB` << `10 MB`); total added since base incl. history `44.97 MB` (`< 100 MB` limit); 0 new symlinks; 0 submodules; 0 nested `.git`; `logs/`, `artifacts/`, `CLAUDE.local.md` untracked; 0 secret patterns across 320 changed files (`trufflehog` full scan still required before public trajectories upload). |
| Native Halo 1.3.0 runtime compliance | **PASS** | Training uses unmodified `scripts/training/sft.py` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; serving uses unmodified `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (native `HummingLinearKernel` + `MarlinLinearKernel` + INT4 PLE); zero changes to `pyproject.toml` / `uv.lock`. |

---

## 2. Critical Pre-Submission Gaps & Blockers Identified (Actionable Before Dec 9–13 Freeze)

### Blocker 1 (HIGH): `scripts/edgethink/reproduce_eval.py` Does Not Exist Yet
- `configs/edgethink/final_evaluation_manifest.json` specifies:
  - `run.command`: `python scripts/edgethink/reproduce_eval.py --base-model google/gemma-4-E4B-it --trained-model <PUBLIC_FLAGSHIP_REPO> --out-dir /tmp/edgethink_eval_out --seed 0 --report_to=none`
  - `finetune.eval_command`: `python scripts/edgethink/reproduce_eval.py --model <PUBLIC_FLAGSHIP_REPO> --out-dir /tmp/edgethink_eval_out --seed 0 --report_to=none`
- **Audit finding:** `scripts/edgethink/reproduce_eval.py` is **MISSING** (`Test-Path` = `False`).
- **Required implementation before submission freeze:**
  1. Build a single self-contained `scripts/edgethink/reproduce_eval.py` that runs inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on 1 GPU with **zero credentials (`HF_TOKEN` not required)**, **zero package installs**, **zero uploads (`--report_to=none`)**, writing **all outputs strictly outside the repo** (`/tmp/edgethink_eval_out`), and supporting BOTH:
     - Connecting to an already-running server via `VLLM_SERVER_URL` if set, OR launching local `vllm serve` on `127.0.0.1:8000` automatically (with `VLLM_ALLOW_INSECURE_SERIALIZATION=1` set inside the script only if needed — wait: verify whether public packed `H3-QAT-4` even needs `VLLM_ALLOW_INSECURE_SERIALIZATION=1` when serving via `vllm serve`, and keep it explicit!).
     - Scoring public eval data (hosted in our public HuggingFace eval dataset repo, NOT `artifacts/` which is gitignored!) across `dev_math`, `IFEval`, `MMLU-Pro`, `BFCL` (or a fast subset for `run.command` to stay well inside the **30-minute judge rerun budget** — e.g., `run.command` runs a compact 3–5 min verification + full `finetune.eval_command` runs the complete 710-prompt suite in `< 15 min/seed` on 1× RTX PRO 6000, well under the `< 2h/seed` budget!).
  2. **CRITICAL `base_commit` compatibility rule (`AGENTS.md`):** Remember `AGENTS.md`: *"It runs on unmodified Halo at `base_commit` too. Use scripts and config keys the base already has."* Wait — on `ft-*` post-training tracks, the judges run `finetune.eval_command` from the submitted repo against BOTH the base model (`google/gemma-4-E4B-it`) and the trained model (`<PUBLIC_FLAGSHIP_REPO>`) across 3 seeds, whereas `run.command` is tested on both `base_commit` and the submitted commit (or for `ft-*`, a fast `python -c ...` or `halo` check / `eval_command`). Verify `run.command` works from a fresh clone on BOTH `base_commit` and `work` inside `halo:vllm-0.32.0-1.3.0` before setting `final_review: true`!

### Blocker 2 (HIGH): 17 Empty Required Fields in `competition/submission.yaml` & `SUBMISSION.md`
Currently empty (expected while pre-freeze, MUST be populated together in the final commit):
- Section 1: `title`, `description`, `partner_tracks` (add `"baseten"` once P0.1 real Baseten pilot is included, alongside `"modal"`!)
- Section 2: `run.command`, `run.config`, `run.hardware` (`"RTX 6000 PRO"` exact enum string!), `run.minutes`
- Section 3: `result.metric`, `result.unit`, `result.baseline`, `result.value`, `result.repeats` (`3`), `result.seed`, `result.conditions`, `result.points`
- Section 5 (`finetune`): `checkpoint`, `recipe`, `command`, `dataset`, `dataset_code`, `generated_with`, `eval_command`, `eval_data`, `post` (X link)
- Section 6 (`partner`): `used`, `url`, `video` (must match the writeup's `"Platforms used"` section with exact compute spent on Modal and Baseten!)
- Section 7: `trajectories` (must run `trufflehog` secret scan, redact, compress, upload to HF if `> 10 MB`), `builds_on` (confirm exact upstream credits with owner), `writeup` (public HF Space or Lovable URL), `artifacts`, `agents`, `limitations`, and `final_review: true` (ONLY on owner authorization!).

### Blocker 3 (MEDIUM): Public Artifacts & Attribution Checklist Before Cutoff
- **Public HF checkpoint:** Publish finalized flagship (currently `H3-QAT-4`, private copy `johannn05/edgethink-h3-qat-4-fallback`, SHA-256 `83f8829e...`) as a public HF model repo with a model card explicitly stating it is for the **White Circle Halo Competition**.
- **Public HF datasets:** Publish full training dataset (`shortest_natural_sft`, noting exact teacher & upstream prompt licenses/attribution: Google Gemma-4-E4B-it, AllenAI Tulu-3, NousResearch Hermes, DeepScaleR — keeping all quarantined NuminaMath human solutions excluded) and public non-sealed evaluation split, each with a dataset card naming the **White Circle Halo Competition**.
- **License & attribution notices:** Preserve NVIDIA `Nemotron-Science-v1` CC BY 4.0 attribution wording for `validation_160_v2` / pilot STEM tasks, Google Gemma Terms of Use for `google/gemma-4-E4B-it`, and explicit disclosure that Baseten Sandbox was used ONLY for deterministic bounded computation (zero Baseten Model API teacher text in training).
- **Trajectories & secrets:** Run `docker run --rm -v "$PWD:/pwd" trufflesecurity/trufflehog:latest filesystem /pwd/trajectories` before compressing & uploading agent trajectories. Never commit secrets, tokens, or `reference/` data.
- **Minor stale line in `configs/edgethink/final_evaluation_manifest.json`:** Line 135 lists Google Official W4 QAT as `google/gemma-4-E4B-it-qat-int4-unquantized`; the actual served W4A16 Marlin Hub ID used in `#22F`, P0.1, P0.2, and P0.3 is **`google/gemma-4-E4B-it-qat-w4a16-ct`** @ revision `6cd26aaa2357fb2bad8c51699a7558a4d1a965bb` (`11,513,861,828` B). Update in this commit!

### Owner-Only Sealed Final Math Commands (MATH-500 + AIME 2024–2026)
- Agents NEVER read `reference/` or launch sealed benchmark runs directly without owner execution/verification.
- After Wednesday Dec 9 flagship freeze, the owner runs the locked 3-seed (`0, 1, 2`) sealed math evaluation (`500` MATH-500 + `90` AIME 2024–2026 = `590` items × `3` seeds = `1,770` completions per model, `temperature=1.0, top_p=0.95, top_k=64, max_tokens=6144`) from the dedicated `$16` HF final-validation allocation on `H3-QAT-4` (flagship), `Google Official W4 QAT`, `Stock BF16`, and optional `W4-4` ablation (`~$4.50` total HF), grading locally via `evaluation/math_grader.py` against pinned revisions in `configs/edgethink/final_evaluation_manifest.json` lines 205–208 (`MATH-500@6e4ed1a2`, `aime_2024@2fe88a2f`, `aime_2025@c94da77e`, `aime_2026@d61f4868`).

---

## 3. Forced Reasoning-Budget Evaluation Readiness Audit (`1024 / 2048 / 4096`)

Audited `scripts/edgethink/reasoning_budget_eval.py`, `configs/edgethink/reasoning_budget_spec.json`, and `tests/edgethink/test_reasoning_budget_eval.py` against Halo 1.3.0's native `vllm-0.32.0-1.3.0` runtime:

1. **Strict Methodological Distinction (Three Distinct Regimes — Never Conflated):**
   - **Retrospective `A@B` (already measured in Wave D/E `#22F`/`#23F`):** Post-hoc filtering of unconstrained `6144`-token rollouts by whether total tokens `<= B`. Measures natural stopping efficiency, NOT inference-time budget enforcement.
   - **Condition A — Hard Total-Token Cutoff (`max_tokens = B_total`, no `thinking_token_budget`):** Truncates generation abruptly at `B_total`; if the model is still inside `<|channel>thought`, no `<channel|>` or `\boxed{}` is emitted, causing severe truncation collapse.
   - **Condition B — Genuine Forced Reasoning Closure with Final-Answer Reserve (`max_tokens = B_total`, `thinking_token_budget = B_total - 256`):** Uses native `vllm-0.32.0-1.3.0` `--reasoning-parser gemma4` + Model Runner V2 patches (`docker/vllm/patches/vllm_reasoning_forced_end_patch.py` and `vllm_thinking_budget_completion_patch.py`, verified in repo via `halo/environments/rollouts/engine_wire.py::_thinking_cap_fields`) to force Gemma-4's single `<channel|>` close token (ID `101`) after `B_total - 256` thinking tokens, reserving `256` tokens for clean visible final-answer synthesis (`\boxed{}`).
2. **CPU Readiness Status:** **READY & TESTED** (`reasoning_budget_eval.py` implements `build_reasoning_serve_command`, `build_matched_request_payload`, `inspect_channel_structure`, and paired summary).
3. **One Remaining Live GPU Unknown (Mandatory Cheap Smoke Gate Before Full Sweep):**
   - Verified in Halo code for `/v1/chat/completions`; **unverified live** whether `/v1/completions` accepts `thinking_token_budget` on `vllm-0.32.0-1.3.0` (if HTTP 400, fallback cleanly to `/v1/chat/completions` with the pinned Gemma-4 template and verify exact prompt-token parity) and whether Gemma-4 E4B cleanly emits `\boxed{}` in the 256-token reserve without malformed transitions.
   - **Costed Execution Path (Not Launched Yet):**
     - Mandatory 16-prompt smoke gate on `H3-QAT-4` at `B = 1024` (Condition A vs B): **`~$0.40`** HF RTX PRO 6000.
     - Full 4-model (`H3-QAT-4`, `Google W4 QAT`, `W4-4`, `Stock BF16`) × 3 budgets (`1024, 2048, 4096`) × 2 conditions on `dev_math` (150 items, seed 0): **`~$2.52`** HF RTX PRO 6000.
