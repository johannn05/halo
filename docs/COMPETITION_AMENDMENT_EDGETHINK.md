# Competition Amendment: *Gemma EdgeThink*

**A dated amendment to the *Where the Bits Go* protocol, covering the Dec 1–10, 2026 competition sprint.**

* **Date:** 2026-11-30. **Amendment version:** 1.0.
* **Applies on top of:** `docs/preregistration.md` v3.2 at commit `7af5d7d`. That document, `configs/protocol.yaml` and `configs/pilot.yaml` are not edited by this amendment.
* **Machine-readable values:** `configs/competition_edgethink.yaml`.
* **Status of this document:** written before any GPU run and before any sealed benchmark output exists.

> **2026-12-02 Competition Addendum.** Written before any GPU run. Where the text below differs, these values hold:
>
> * **Halo:** release 1.3.0, `competition` branch, base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`
>   (`e4048dd7`). Every mention of Halo commit `99d71e5` below, including `halo_commit` in the machine-readable
>   values, describes the version the amendment was first written against.
> * **Track:** `ft-gemma` (Google DeepMind, Best Gemma Post-Train) is the primary and only model track. The
>   Hugging Face track (`ft-hf`) of §3 is not entered. Best-use tracks are entered only for platforms the work
>   substantively ran on.
> * **Cutoff:** 2026-12-10 23:59 CET, which replaces the "Dec 10, 9:00 AM PST" of §7 and the
>   `submission_deadline_pst` value.
> * **Patch items:** the Halo line numbers of §3 and of `docs/preregistration.md` §5.4 refer to `99d71e5`. The
>   audit of the 1.3.0 seams is `docs/HALO_130_SEAM_AUDIT.md`.
>
> The frozen configs and `docs/preregistration.md` are not edited by this addendum.

---

## 1. What this amendment is, and what it is not

*Gemma EdgeThink* is the competition entry of the *Where the Bits Go* project: a W3A16 `google/gemma-4-E4B-it` that is recovered by distillation and then tuned with reinforcement learning to reach correct answers in fewer tokens. It is an engineering result for a competition.

The pre-registered study is a different thing: a matched-budget comparison of recovery objectives with a frozen decision rule. This amendment keeps the two apart.

| | Competition sprint (Dec 1–10) | Confirmatory study (Dec 11–28) |
|---|---|---|
| Purpose | best quantized Gemma under the competition rules | test H1a–H1c as registered |
| Governing document | this amendment | `docs/preregistration.md` v3.2 |
| Selection on `dev_math` | allowed and used (pilot winner, tier, reward readiness) | only as the protocol permits |
| Compute across arms | unequal by design: the main budget goes to one arm | matched accelerator-hours |
| What a result means | "this pipeline produced this model" | a registered comparison with the six-outcome rule |

**Rules that follow from the separation:**

1. Both protocol versions stay preserved in git (`preregistration-v3.1`, and v3.2 at `7af5d7d`).
2. A stage that was selected on dev, or that received extra compute, is **never** presented as a matched-compute causal comparison. The main distillation run and both GRPO arms are such stages.
3. When the OPD-vs-EOPD pilot is run (Level 2 and above), **both** pilot checkpoints and their full training states are archived at equal budget, same seed and same warm-start. Those two checkpoints are the only sprint artifacts that qualify as a matched pair for the confirmatory H1c comparison.
4. The confirmatory arms' checkpoints, decode configuration and analysis code are frozen and hashed at the Day-6 freeze, **before** any sealed MATH-500 completion is generated for any purpose. Competition evaluation on MATH-500 therefore cannot inform a confirmatory decision.

### Consequences for the v3.2 schedule (recorded deviations)

* v3.2 planned the matched three-arm recovery and its sealed evaluation inside Dec 1–10. Under this amendment the sprint's main budget goes to the competition pipeline; the confirmatory evaluation of the archived matched pair moves to Dec 11–28.
* The matched pair is trained at the **pilot** budget, which will be smaller than the `P = 2000` prompts per arm planned in v3.2 §4.3. The confirmatory report states the realized exposure. If it is below the 1,000-prompt minimum of v3.2 §4.4, the H1c comparison is reported as under-exposed, or both arms are continued to a matched budget with later compute before evaluation; it is not silently reported as the planned study.
* At **Level 1** no EOPD arm is trained. H1c (EOPD vs. OPD) then cannot be evaluated from sprint artifacts and is deferred in full.
* Continued QAD (`2b`) is not trained in the sprint. The QAD-vs-OPD comparison of v3.2 is deferred.
* The sealed-evaluation sample counts of v3.2 §6.1 are replaced, for the sprint only, by §6 below. The confirmatory `n = 8` evaluation of the matched OPD/EOPD pair is still owed and is run in Dec 11–28.

---

## 2. Related work and how this entry differs

* **OnQ** (Zheng et al., `arXiv:2610.29378`): recovers low-bit reasoning with on-policy distillation on the student's own prefixes plus a candidate-wise Dynamic KL that mixes forward and reverse KL, on Qwen3 at 2 and 3 bits. EdgeThink also distills on student prefixes, but uses the published OPD and additive EOPD objectives unchanged, and does not implement Dynamic KL.
* **QUASAR** (Counathe et al., `arXiv:2608.13966`): lowers the loss floor of quantization-aware training by loss-aware reconstruction of the latent weights at each step. EdgeThink keeps plain round-to-nearest with an identity STE and does not implement QUASAR's reconstruction; it is cited as the stronger quantizer-side alternative.
* **LACONIC** (Liu et al., `arXiv:2602.14468`): length-aware constrained RL that enforces a token budget with a length cost whose scale is adapted during training. The EdgeThink reward (§4) borrows the idea of a budget-relative length cost, but it is **stateless**: a fixed coefficient, no dual variable, no adaptation. It is LACONIC-inspired and is not an implementation of LACONIC.
* **Lotfi et al.** (`arXiv:2606.00206`) and **Jin et al.** (`arXiv:2603.07079`) are used exactly as specified in `docs/preregistration.md` §3.3 and §3.6.

---

## 3. Competition rules and tracks

* **Required training path:** recovery and RL run through Halo (commit `99d71e5`) with the minimal documented patch of `docs/preregistration.md` §5.4, as the competition Terms (§4.2) require. The standalone synchronous loop is **excluded** from the competition entry. Section number and wording are re-confirmed against the published Track Rules on Day 1.
* **Primary track:** Google DeepMind — *Best Gemma Post-Train*.
* **Secondary track:** Hugging Face — *Best Post-Train*.
* **Conditional tracks:** *Best Use of Modal* and *Best Use of Baseten* are entered **only if** credits are granted and the corresponding runs execute natively on that platform. No entry is made on the basis of a port or a re-run of results obtained elsewhere.

**One further Halo change beyond the four of §5.4.** Halo's online GRPO script builds its reward functions from configured reward terms and its registered graders. Supplying the reward of §4 needs either a small registered grader for a new reward term or a direct callable at the script's `reward_funcs`. This is a fifth, documented patch item.

### Cut or deferred for the sprint

* Continued QAD arm; matched three-arm comparison at full budget (deferred to the confirmatory window).
* Matched random-position additive-FKL control and the second matched seed pair (v3.2 reserve items 1–2).
* H1b nested predictive models and the blinded manual audit (Stage 2A).
* H2 verifier-only vs. hybrid comparison (Stage 2C).
* Packed-weight latency, memory or cost measurements (Stage 2B). No such number is claimed.
* Adaptive length control (LACONIC's primal-dual update), Dynamic KL (OnQ) and loss-aware reconstruction (QUASAR).
* `n = 8` on every arm, and the AIME secondary benchmark unless Level 3 compute is available.

---

## 4. Technical contracts

### 4.1 Distortion-proxy prompt sampling
For each cached BF16 teacher trace $i$ of `train_math`, one teacher-forced forward pass of the W3 PTQ model gives a per-token divergence $D_t$ (the top-64 teacher-renormalized forward KL of `docs/preregistration.md` §3.4) and the length-normalized score
$$S_i = \frac{1}{T_i}\sum_{t=1}^{T_i} D_t .$$
$S_i$ is a **quantization-distortion proxy**. It measures how far the quantized model's next-token distributions moved on the teacher's prefix. It is **not** a confirmed rollout failure and is never described as one.

Training prompts are drawn from a mixture: with probability 0.5 uniformly from the high-distortion stratum ($S_i$ at or above the median), with probability 0.5 uniformly from all prompts. Every prompt keeps non-zero probability. Implemented in `objectives.compute_distortion_sampling_weights`.

### 4.2 Distillation policy
* All levels start from the evaluated **Shared QAD warm-start**.
* **Level 1:** commit directly to **Vanilla OPD**.
* **Level 2 and above:** a dev-only **OPD vs. EOPD successive-halving pilot** — two arms, equal budget, same seed, same warm-start — after which the main distillation budget goes to the dev winner. Selection metric: `dev_math` accuracy; within a 1.0 pp margin, lower `dev_math` tokens per correct; if still tied, Vanilla OPD. Both pilot checkpoints and full training states are archived (§1, rule 3).
* The main-budget run is a dev-selected, unequal-compute stage (§1, rule 2).

### 4.3 Correctness-gated excess-length reward
With $L$ the number of generated tokens, budget $B = 2048$, $\lambda = 0.25$ and cap $c_{\max} = 2.0$:
$$r(y) = \begin{cases} 1 - \lambda \min\!\left(\max\!\left(0,\, \dfrac{L - B}{B}\right),\, c_{\max}\right) & \text{if the final answer is correct and the format is valid} \\[2ex] 0 & \text{otherwise} \end{cases}$$

* A valid, correct answer scores in $[0.50,\, 1.00]$: 1.0 up to 2,048 tokens, 0.875 at 3,072, and 0.50 from 6,144 tokens on.
* An incorrect, malformed, non-compliant or unclosed completion scores exactly 0, whatever its length. Brevity alone is never rewarded.
* Valid format: a `\boxed{...}` answer after the thought closer, in a completion that follows the thinking format. Grading uses the project parser and `evaluation.answers_match`.
* The reward is stateless and has no adaptive term (§2).
* Implemented in `objectives.score_correctness_gated_length_reward`.

### 4.4 GRPO contract (identical for both arms)
Two arms from the same recovered distillation checkpoint, differing **only** in the reward:

| Arm | Reward |
|---|---|
| **Correctness-Only GRPO** (control) | 1 for a correct, valid answer, else 0 (`objectives.make_trl_correctness_only_reward_fn`) |
| **Efficiency-Aware GRPO** (flagship) | the reward of §4.3 (`objectives.make_trl_efficiency_reward_fn`) |

Shared Halo settings: `scale_rewards: "batch"`, `scale_rewards_std_floor: 0.05`, `drop_degenerate_groups: true`, `use_maxrl: false`, `use_rlrr: false`, `num_generations >= 4`, `remove_unused_columns: false`.

* **Why batch scaling with a floor.** The advantage is $(r - \bar r_{\text{group}}) / (\max(\sigma_{\text{batch}}, 0.05) + 10^{-4})$. A group in which every completion is correct and lengths differ by a few tokens has rewards that differ in the fourth decimal; per-group standardization would stretch that noise to full-scale advantages, and the batch scale does not. `objectives.batch_normalized_grpo_advantages` is a standalone reference for this computation.
* **Why drop degenerate groups.** A group whose rewards are all equal (in particular an all-wrong group) has zero advantage but would still dilute the loss normalizer.
* **Reward callable.** Token length is read from `completion_ids`, not re-tokenized text. The text is rebuilt from those ids with special tokens kept, because the format check depends on the channel markers. Halo's built-in `accuracy_reward` is **not** used: it compares strings (so `0.5` and `1/2` differ) and knows neither the thinking format nor the length.

### 4.5 Day-5 learning-signal readiness gate (mandatory)
Before any GRPO budget is spent, score a prompt slice with `num_generations` rollouts per prompt from the recovered distillation checkpoint and compute the group diagnostics (`objectives.compute_grpo_group_diagnostics`). GRPO starts only if all three hold (`objectives.evaluate_day5_grpo_readiness_gate`):

1. all-wrong group fraction $\le 0.60$;
2. fraction of groups with a non-zero shaped advantage $\ge 0.25$;
3. valid-format rate $\ge 0.85$ (amended to 0.75 on 4 December 2026, §10).

If the gate fails, the sprint does not start an RL stage on sparse or dead gradients: it continues distillation or adjusts the prompt slice, and the recovered distillation checkpoint becomes the entry. Premature-stop, truncation and penalty-saturation rates are logged with the gate.

---

## 5. Compute tiers

| Tier | GPU-hours | Distillation | RL |
|---|---|---|---|
| **Level 1** | 50–100 | Vanilla OPD directly | both GRPO arms if the Day-5 gate passes |
| **Level 2** | 100–200 | OPD vs. EOPD pilot, then the dev winner | both GRPO arms if the Day-5 gate passes |
| **Level 3** | 200–400+ | as Level 2 | as Level 2, with the remaining budget on longer runs and the secondary benchmark |

The tier is fixed at Gate 4 from measured throughput (the Day-1 compute rebalancing gate of `configs/pilot.yaml`) and written into `configs/locked_run.yaml`.

---

## 6. Evaluation

**Sealed MATH-500, standard evaluation sampling:**

| Arm | Samples per problem |
|---|---|
| Efficiency-Aware GRPO (flagship) | 8 |
| Correctness-Only GRPO (control) | 8 |
| BF16 teacher | 4 |
| Official Gemma W4 QAT | 4 |
| W3 PTQ | 4 |
| Recovered distillation checkpoint (OPD or EOPD) | 4 |
| W3 PTQ + decode-time penalty | 2–4 |
| Shared QAD warm-start | 2 |

* **Pass@8 is reported only for arms with `n = 8`.** Arms are compared at a $k$ both support.
* **Fixed-budget frontier** at 512, 1,024, 2,048, 4,096 and 8,192 tokens (`evaluation.compute_budget_frontier`). The quantity is labelled **"correct completion within token budget"**: a completion counts when it is correct and used at most $B$ tokens. It is derived from archived natural completions and is **not** the accuracy of a model prompted or truncated to $B$ tokens. Both statements accompany every table and figure that shows it.
* **Efficiency honesty.** As in `docs/preregistration.md` §2, sprint efficiency is token efficiency on W3-grid weights stored as BF16. No latency, memory or cost saving is claimed.
* The flagship-vs-control comparison shares a checkpoint, a budget and every setting except the reward, so it is a controlled comparison of the length term at one seed. It is reported with paired bootstrap intervals and stated as a single-seed result.

---

## 7. Schedule

| Date | Milestone |
|---|---|
| Dec 1–2 | Gates 1–4: environment and Track Rules; Halo patch and hardware parity gates; miniature quantized OPD and GRPO runs; throughput profiling, tier lock, `dev_math` baselines |
| Dec 3 | Shared QAD warm-start |
| Dec 3–4 | Distillation (pilot at Level 2+, then the main run) |
| Dec 5 | Day-5 readiness gate; GRPO arms start if it passes |
| **Dec 6** | **Hard checkpoint freeze** |
| Dec 7–9 | Sealed evaluation, statistics, clean-container reproduction |
| **Dec 10** | **Submit before 9:00 AM PST** (time confirmed against the Track Rules on Day 1) |

---

## 8. Gate 4 warm-start amendment (research lead, 2 December 2026)

**What changed.** The warm-start gate of `docs/preregistration.md` §4.2 requires `repetition_8gram_rate < 0.40`,
the share of completions in which some 8-gram occurs at least twice. Measured on the frozen `dev_math` split before
any training, the BF16 teacher itself scores **100.0%**: a long
derivation restates its own formulas. The criterion cannot be met by any checkpoint that reasons the way the
teacher does, so it no longer decides the gate. The preregistration is not edited, and the rate is still computed
and reported for every checkpoint.

**What decides Gate 4 instead.** The health of a distilled checkpoint relative to the BF16 baseline of
2 December (one sampling seed, `logs/gate3_baselines_20261202.json`):

| Suite | Quantity | Rule | BF16 | Threshold |
|---|---|---|---:|---:|
| `dev_math` | accuracy | at least 0.85 of BF16 | 52.7% | >= 44.8% |
| `dev_math` | valid format | at least 0.90 of BF16 | 82.0% | >= 73.8% |
| `dev_math` | hit the token limit | at most BF16 + 5.0 points | 4.7% | <= 9.7% |
| `dev_math` | `mean_repeated_ngram_ratio` | at most BF16 + 0.05 | 0.187 | <= 0.237 |
| `dev_math` | `degenerate_loop_rate` | at most BF16 + 0.05 | 90.7% | <= 95.7% |
| IFEval | prompt-level, overall | at least 0.95 of BF16 | 79.4% | >= 75.4% |
| MMLU-Pro non-math | accuracy | at least 0.95 of BF16 | 66.2% | >= 62.9% |
| BFCL | overall | at least 0.95 of BF16 | 83.1% | >= 79.0% |

IFEval with thinking on and with thinking off, and BFCL's call and irrelevance items, are tracked beside these and
decide nothing.

**The added diagnostic.** `degenerate_loop_rate` is the share of completions in which some 8-gram occurs at least
5 times or some 16-gram at least 3 times (`evaluation.parsing.compute_degenerate_loop_rate`). It is added beside
`repetition_8gram_rate` and `mean_repeated_ngram_ratio` and replaces neither. Measured on the saved BF16
predictions it is 90.7% on `dev_math`, so the criterion built on it is
close to its ceiling and constrains little; that is recorded here, not corrected.

**Scope.** Gate 4 is decided on `dev_math` and the three frozen retention suites. The sealed benchmarks are not
read. The evaluator is `scripts/edgethink/gate4_health.py`.

**Also ruled on 2 December.** The training mix is `mix_75_25_v2`: half of the instruction-following and half of
the general-QA supervised tokens come from rows rendered exactly as the hub template renders a thinking-off row.
Training hardware for Gate 4 and for the Path B offline GRPO of Gates 5 and 6 is one Modal H200 at `max_length`
8,192.

## 9. Quantization grid amendment: W3 with group size 64 (research lead and participant, 3 December 2026)

**What changed.** The quantizer's group size goes from 128 to **64**. The pre-registered grid of
`docs/preregistration.md` §2 gave every 128 input weights of a row one scale; the active grid gives every 64 one.
The preregistration is not edited: its numbers (3.125 bits per weight and the size ratios that follow) describe
the pre-registered grid.

**What did not change.** Three-bit symmetric codes on the 7 levels `{-3, ..., 3}`, a dynamic per-group absmax
scale stored in BF16, round-half-to-even, the identity straight-through gradient, 16-bit activations (W3A16), and
the same 258 decoder linears under `model.language_model` (3,890,216,960 weights). Nothing outside them is
quantized.

| | Pre-registered (`g=128`) | Active (`g=64`) |
|---|---:|---:|
| Bits per weight, decoder linears | 3.125 | **3.250** |
| Decoder linears as packed codes and scales | 1,519.6 MB | 1,580.4 MB (+60.8 MB) |
| Text-only checkpoint, bits per weight | 9.29 | 9.36 |
| Multimodal checkpoint | 9.62 GB | 9.68 GB |

The packed-runtime verdict stays `token_efficiency_only`: the weights are stored and served as BF16, and no size,
memory or latency saving is claimed for either grid.

**Why.** On the dev splits (never the sealed benchmarks), with one sampling seed per checkpoint:

- The untrained student starts closer to the teacher: held-out loss 0.618 at `g=64` against 1.006 at `g=128`.
- One epoch on `mix_75_25_v3` brought `g=64` to a held-out loss of 0.156. `g=128` was at 0.196 after the same
  epoch and needed a further 2,051 steps on `mix_75_25_v4` to reach 0.155.
- At that equal loss the two checkpoints score the same within sampling noise (table below).

So `g=64` is promoted as the cheaper route to a given loss. It has not been shown to reach further than `g=128`;
Run C on `mix_75_25_v4` is the test of that. Two cautions belong beside the decision. The `g=64` epoch ran at
learning rate 1.5e-5 and the `g=128` epoch at 5e-6, so group size and learning rate are not separated. And the
change was decided after seeing `g=128` results on `dev_math` and the retention suites: it is a deviation from
the pre-registered grid, declared here before any `g=64` result on `mix_75_25_v4` exists.

**The ablation ladder on the pre-registered grid is kept**, with its checkpoints and scores:

| Checkpoint | Grid | Held-out loss | dev_math | IFEval | MMLU-Pro | BFCL | Gate 4 |
|---|---|---:|---:|---:|---:|---:|---|
| BF16 teacher | none | | 52.7% | 79.4% | 66.2% | 83.1% | reference |
| W3 PTQ | `g=128` | 1.006 | 0.0% | 22.5% | 0.4% | 10.0% | |
| v3 epoch 1 | `g=128` | 0.196 | 18.0% | 63.7% | 38.3% | 81.2% | 3 of 8 |
| v4 scaled (Run A) | `g=128` | 0.155 | 28.7% | 72.5% | 45.4% | 83.8% | 2 of 8 |
| v3 epoch 1 (Run B) | `g=64` | 0.156 | 26.7% | 67.5% | 48.8% | 81.9% | 3 of 8 |

The recipe `qad_w3_g128.yaml` stays as Run A ran it, beside the active `qad_w3_g64.yaml`. The launchers accept the pre-registered group
size from a distillation recipe only, and a run on it is labelled as the ablation grid wherever it writes.

**Gate 4 is unchanged.** The criteria of §8 decide it, MMLU-Pro non-math at 62.9% or more included. Beside them,
the Gate 5 rollouts are generated only from a checkpoint that reaches `dev_math` 36.0%, IFEval 74.0%, MMLU-Pro
non-math 60.0% and BFCL 79.0% with no completion opening the thought channel twice in a row. That floor decides
whether rollouts are worth generating; it is not Gate 4.

**Also added on 3 December: accuracy within a token budget.** `A(1024)` and `A(2048)` are the share of `dev_math`
items answered correctly in a completion of at most 1,024 and 2,048 tokens
(`evaluation.compute_budget_frontier`, reported by `gate3_baseline_report.py` and `gate4_health.py`). They are
read off completions generated under the usual 8,192-token limit, not measured on a model stopped at the budget,
and they decide no gate.

**Where the grid lives in the code.** `scripts/edgethink/launcher_common.py` (`QUANTIZER`, `ABLATION_GROUP_SIZES`),
the recipes, and `evaluation/generation.py` (`W3_GROUP_SIZE`). Left as they were:

- `quantization.DEFAULT_GROUP_SIZE` is still 128, the pre-registered value; every launcher names its group size.
- `scripts/edgethink/gate12_probe.py` still probes `g=128`. Gates 1 and 2 ran on that grid and were not run again.
  The served checkpoint is plain BF16 with the base model's parameter names, so what the engine loads does not
  depend on the group size.
- `manifests/gemma4_module_manifest.json` was built at `g=128`. Every `in_features` it lists is a multiple of 128,
  so the same 258 layers tile exactly at 64.

---

## 10. Competition flagship lock: Pilot B1 (research lead and participant, 4 December 2026)

**Scope.** This is the precision lock of the **competition flagship only, not a global research lock.** The uniform
`W3` grids stay an active research branch with their checkpoints and recipes: `W3 g=64` (§9, Run C, the code's
default grid and both QAD recipes), the pre-registered `W3 g=128` ablation ladder, and `W3 g=32` with fixed `act`
clipping factors (Pilot A, pinned at steps 400, 800 and 974, 3.500 bits per weight). `stock_w4_ptq_g64` stays the
safety net, unchanged. Raw `s(t)`-weighted PCD stays retired.

**The flagship grid (B1).** Group size 64 on the same 258 decoder linears; symmetric codes, BF16 scales,
round-half-to-even, the identity straight-through gradient, 16-bit activations.

| Modules | Bits | Levels | Scale |
|---|---:|---:|---|
| `q_proj`, `k_proj`, `v_proj`, `o_proj`, `down_proj` | 4 | 15 | dynamic absmax per group |
| `gate_proj`, `up_proj` | 3 | 7 | `clip_factor x absmax` per group, the factors fixed from the `act` calibration of the stock model |

The clipping factors are the file `stock_w4_attn_down_act.clip_factors.safetensors` (SHA-256
`07efb08dd06862b2588c3b34248f06f68b82ac12f251261ffa95e489c10e12e5`), bound by
`configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json`; every launcher checks the file's hash, size and
tensor shapes before it snaps anything.

**The checkpoint (`paths.path_c`).** `runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600` on the Modal Volume:
600 distillation steps from the stock model on `mix_55_22_13_10_correct`, `model.safetensors` SHA-256
`533a361a3fdf6da10b0c68c474177a74a096cd23716a6839657c83d2da9e914d`; its snapped export's 258 linears hash to
`33ed86c4f08f85c9de1c6db06a94ca064e2a798bc849fb37476048e99c9bd96f`.

**Three bit counts, kept apart.**

| | Bits per weight |
|---|---:|
| Numerical codebook, 258 decoder linears (56.6% of their weights on 7 levels, 43.4% on 15) | **3.684** |
| Physical storage, 258 decoder linears: the `W3` codes inside 4-bit words of a `compressed-tensors` `pack-quantized` checkpoint, BF16 scales per 64 | **4.250** |
| Whole model, numerical / as stored (embeddings and towers in BF16) | **9.967 / 10.244** |

The stored checkpoint is 10.17 GB (10,168,791,300 bytes) and loads in unmodified vLLM 0.32.0 with
`MarlinLinearKernel`: 10.07 GiB of weights on the GPU against 15.36 GiB for the BF16 snap, 1,216 against 986
tokens per second on a 32-prompt batch, top-1 agreement 99.1% with the BF16 snap on 1,520 positions. A native 3-bit
layout packs to 3.797 bits but vLLM 0.32.0 refuses it at weight load. No storage below 4.25 bits is claimed.

**The evidence, without a claim of equivalence.** On the four frozen suites, three sampling seeds on one GPU type
(`rtx-pro-6000`): `dev_math` 48.2% (SD 1.9), IFEval 78.3% (1.6), MMLU-Pro non-math 61.8% (2.0), BFCL 80.8% (2.6),
and 0 of 2,130 completions opening the thought channel twice in a row. It meets the Gate 5 rollout floor on the
three-seed mean but not on every seed (seed 1: BFCL 78.8%; seed 2: MMLU-Pro 59.6%). Against BF16 on the same GPU
type it is **6.5 points under on MMLU-Pro (95% interval -11.1 to -2.2) and 6.4 under on `dev_math` (-12.4 to
-0.4)**. B1 is not equivalent to the teacher, and no interval here would show equivalence. It was chosen because
uniform `W3 g=32` ended its epoch at 52.9% on MMLU-Pro, 7 points under the floor, while B1 meets it.

**Day-5 readiness gate: the valid-format floor goes from 0.85 to 0.75.** The other two criteria are unchanged
(all-wrong groups at most 0.60; groups with a non-zero shaped advantage at least 0.25). The pre-registered 0.85
sat above what the BF16 teacher itself does on plain prompts: 82.0% and 83.3% of `dev_math` completions carry a
boxed answer in its two runs, and QUASAR's `W4` checkpoint 82.7%. B1 step 600's rollouts (100 problems x 8)
reach 79.4%, with 61% (correctness only) and 73% (length-aware) of groups carrying a gradient. A floor of 0.75
keeps the gate's purpose, refusing a policy that has lost the answer format, without asking a quantized student
for more than the teacher shows. In the code: `objectives.DAY5_MIN_VALID_FORMAT_RATE` and
`configs/edgethink/competition_edgethink.yaml`; §4.5 states the pre-registered value.

**GRPO from the lock.** `configs/edgethink/recipes/grpo_path_b_b1_step600.yaml` is `grpo_path_b_offline.yaml`
with the start changed and nothing else: `kl_beta` 0.02, batch-scaled advantages floored at 0.05, degenerate
groups dropped, AdamWBF16, the same for both arms. Its KL reference is Halo's run-start sweep of the wrapped B1
policy, not a model loaded beside it, so KL measures the update and not the snap.
