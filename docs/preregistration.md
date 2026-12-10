# Pre-Registration Protocol (v3.2 Final): *Where the Bits Go*
**Resolving the High-Entropy Branching vs. Overthinking Trade-Off in Low-Bit On-Policy Distillation for Reasoning Models**

* **Status:** Frozen Protocol v3.2. This document is the single authoritative source of truth. It supersedes every earlier draft (RFC v3.0, Final Audit Addendum v3.1 and the frozen v3.1 at tag `preregistration-v3.1`) and closes every P0 item of the pre-GPU audit. Ready for Git tag `preregistration-v3.2`.
* **What changed since v3.1:** architecture and compression numbers are now measured from the real model configuration (§2); loss, optimizer, cache and quantizer contracts are stated in full (§3); H1a–H1c are formalized (§1); the six-outcome rule is made mutually exclusive with a two-sided efficiency band (§6.1); the decode-time penalty baseline is specified against the verbatim marker list (§3.6); schedule, competition path and the Day-1 compute rebalancing gate are fixed (§4.4, §5.4). No sealed benchmark output had been generated when this version was frozen.
* **Execution Structure:**
  * **Stage 1 (Sprint v1.0, Dec 1–10, 2026):** Compute-frontloaded execution on partner GPU credits via the **White Circle Halo Competition** (*Google DeepMind: Best Gemma Post-Train*; judge rerun window Dec 11–17, subject to acceptance & credit confirmation).
  * **Stage 2 (Formalization v2.0, Dec 11–28, 2026):** Tiered post-competition analysis and validation built directly on Stage 1's cached checkpoints and archived telemetry.
* **License & Independence:** Separable Apache 2.0 research codebase (`where-the-bits-go/`) with a minimal documented Halo integration patch (§5.4). Halo is credited in Acknowledgments for compute support.
* **AI-Assisted Development Disclosure:** Gemini/Antigravity (read-only research auditor) and Claude Code (implementation executor) assist development; all math, numerical tests, debugging logs (`docs/RUN_LOG.md`), and empirical claims are verified and owned directly by the author.

---

## 1. Scientific Question, Hypotheses & Causal Boundaries

### Core Research Question
Does adding a teacher forward-KL term at high-entropy positions via **Entropy-Aware On-Policy Distillation (EOPD)** help aggressively quantized (W3A16) reasoning models retain useful solution diversity—or does it re-admit the answer abandonment and repetition loops that 3-bit quantization induces? And does post-training distillation beat a cheap, training-free decode-time logit penalty on accuracy and **tokens per correct answer**?

### Literature Anchors (Verified 2026)
1. **Lv et al. (Jan 2026, `arXiv:2601.14888`):** 4-bit ($g=128$) weight quantization is near-lossless while 3-bit degrades reasoning; KD warm-start stabilizes downstream recovery.
2. **Lotfi et al. (May 2026, `arXiv:2606.00206`):** Under 3-bit PTQ, up to 52% of failures follow a correct intermediate answer (answer abandonment); quantized-vs.-BF16 KL correlates with BF16 entropy ($\rho = 0.92$). A training-free logit penalty on 50 curated marker tokens (their Table 8, Eq. 1) cuts chain-of-thought length 12–23% and these errors by up to 58%. *Key nuance:* high-entropy positions are NOT interchangeable with harmful markers—they also include productive strategy forks.
3. **Jin et al. (ICML 2026, `arXiv:2603.07079`):** In full precision, reverse-KL OPD collapses high-entropy tokens; additive **EOPD** (their Eq. 9) adds a top-$k$ teacher-renormalized forward-KL term (their Eq. 10, $k=16$) to the clipped reverse-KL loss (their Eq. 8) where $H_T > \tau$ ($\tau = 0.8$), lifting Pass@8. Equation numbers verified against the arXiv HTML version.
4. **Chen et al. (Sept 2026, `arXiv:2609.26708`):** Off-policy QAD collapses in closed-loop reasoning; QAD warm-start + online OPD/GRPO restores sub-3-bit reasoning on non-thinking Qwen3/Falcon3 models (does not separate teacher KL from verifier RL).
5. **Yu & Wang (Nov 2026, `arXiv:2611.11450`):** Defines training-inference mismatch $D(c)$ (nats/token) for OPD; failure tolerance is model/task-dependent and can drift ~1.47x mid-run.

### Pre-Registered Hypotheses

**H1a — Localization (Stage 1).** Under W3A16 on Gemma 4 E4B, per-token divergence from the frozen BF16 teacher concentrates at high-entropy teacher positions.
* *Quantities.* On a fixed prefix corpus, score teacher and W3 student on **identical prefixes**. For each active completion token $t$: $H_t$ = full-vocabulary teacher entropy (nats); $D_t = \mathrm{KL}\big(p_T(\cdot\mid c_t)\,\|\,q_\theta(\cdot\mid c_t)\big)$ (nats, full vocabulary).
* *Concentration statistic.* With $S_{15}$ the $\lceil 0.15 N\rceil$ highest-entropy tokens,
  $$C_{15} = \frac{\sum_{t \in S_{15}} D_t}{\sum_{t} D_t}.$$
  Under no concentration $C_{15} = 0.15$; report $C_{15}$ and $C_{15}/0.15$.
* *Rank association.* Spearman $\rho(H_t, D_t)$ with average ranks for ties.
* *Curve.* Mean $D_t$ and mean $H_t$ in 10 equal-count entropy bins.
* *Populations.* Report **teacher-generated prefixes** and **student-generated prefixes** separately; never pool them. Bootstrap CIs resample problems, not tokens. Implemented in `evaluation.compute_h1a_localization`.
* *Support / refutation.* Supported if the problem-level 95% CI of $C_{15}$ lies above 0.15 and that of $\rho$ above 0 on both prefix populations; refuted if either CI of $C_{15}$ lies at or below 0.15; otherwise reported as mixed.

**H1b — Pre-Onset Behavioral Consequence (Stage 1 + Stage 2A Audit).** Features measured strictly before a failure onset predict **answer abandonment** and **repetition loops**, and distinguish them from **productive correction**.
* *Onset definitions (fixed before any outcome is seen, computed without the predictive features):*
  * Repetition loop: `loop_start_token_idx`, the index at which the first repeated 8-gram begins its second occurrence (`evaluation.detect_ngram_repetition`).
  * Answer abandonment (automatic, Stage 1): anchor = the token at which the first correct candidate conclusion ends, from `evaluation.detect_auto_abandonment_v1` (`label_source = "auto_abandonment_v1"`). The label is whether the final answer is missing or incorrect; the anchor does not depend on what follows it.
  * Answer abandonment (manual, Stage 2A): onset marked by the blinded annotator. Manual and automatic labels are analyzed and reported separately; automatic labels are never presented as validated findings.
  * `productive_correction`: an incorrect candidate conclusion in the thought followed by a correct final answer. `redundant_verification`: a correct candidate conclusion re-derived at least once with a correct final answer and no change of answer.
* *Windows.* Positive window = the $W = 64$ tokens strictly before the onset. Negative window = the same token range from a trajectory matched on prefix position with no failure onset within 64 tokens after that position (`evaluation.extract_pre_onset_windows`).
* *Length and censoring controls.* No model is conditioned on final sequence length or anything derived from it; length-conditioned plots are labelled retrospective. A trajectory that ends by exhausting the generation budget is right-censored: it is `truncated`, it is excluded as a negative for any anchor within 64 tokens of its end (enforced in `extract_pre_onset_windows` through the trajectory's `truncated` flag), and it is never counted as failure-free. Trajectories ending on a stop token are complete.
* *Nested predictive models.* Logistic regression, evaluated on held-out problems (5-fold, folds split by `problem_id` so no problem contributes to both sides):
  1. token position + problem difficulty (BF16 per-problem accuracy);
  2. (1) + teacher entropy features of the window;
  3. (2) + teacher–student KL features of the window;
  4. (3) + marker-token signals (single-token proxy mass and exact multi-token phrase probability, kept separate).
  Metric: PR-AUC with problem-level bootstrap 95% CIs, and the paired difference between consecutive models. Supported if the CI of PR-AUC(2) − PR-AUC(1) lies above 0.

**H1c — Intervention (Stage 1).** Forking from an evaluated **Shared QAD warm-start** on matched accelerator-hours, compare **Continued QAD**, **Vanilla Reverse-KL OPD** and **Published Additive EOPD** against each other and against the **decode-time penalty baseline** on MATH-500 Pass@8, tokens per correct answer, and solution diversity. Three competing mechanisms are registered, each with a falsifiable signature:

| Mechanism | Predicted signature (EOPD vs. OPD) | Decision-rule outcome (§6.1) |
|---|---|---|
| **M1 Productive uncertainty:** the forward-KL term preserves useful strategy forks. | $\Delta$ CI above 0; $R$ upper bound $\le 1.10$; abandonment and loop rates not higher; more correct-solution strategy clusters at matched $c$. | `positive_joint_effect` |
| **M2 Destabilizing uncertainty:** the same term re-admits abandonment and loops. | $\Delta$ CI not above 0 with higher abandonment or loop rate, or $R$ upper bound $> 1.10$; the decode-time penalty arm matches or beats EOPD on $T_C$. | `negative_accuracy_effect` or `mixed_trade_off` |
| **M3 Capacity / optimization null:** at W3 the term changes nothing measurable. | $\Delta$ and $R$ inside their equivalence bands; realized gate fraction or forward-KL gradient norm small relative to OPD. | `practical_equivalence` |

M1 additionally requires the matched random-position control (§4.1) to attribute the effect to entropy-specific placement; without it the claim is limited to "additive forward KL at gated positions", not "entropy awareness".

**H2 — Learning Signal Isolation (Stage 2C, Contingent).** Forking from the saved Shared QAD warm-start, compare Verifier-Only GRPO (tracking % zero-variance reward groups) vs. Pure Verifier-Free OPD vs. Hybrid OPD+GRPO. Scoped strictly to verifiable tasks.

**Supporting Diagnostic Lens.** Unseen-text `bpb` (post-April-2026 corpus) and teacher-forced KL closure are secondary diagnostics. Weight Shannon entropy $H(W_q)$ is excluded from the core narrative.

### Explicit Causal Boundaries
* **Within-W3 Regime Only:** No unperturbed BF16-vs.-BF16 OPD control is run; all claims are scoped to comparing recovery objectives within the quantized W3A16 regime.
* **QAD vs. OPD Confounder:** Continued QAD (teacher prefixes, forward KL) and Vanilla OPD (student prefixes, reverse KL) differ on both prefix distribution and KL direction. Report strictly as comparative recovery-method performance (on-policy forward KL is deferred to Stage 2C).
* **EOPD vs. OPD Entropy Causality:** Proving *entropy-specific placement* requires the **matched random-position additive-FKL control**, prioritized #1 among reserve extensions.
* **Single seed.** The core comparison uses one training seed per arm. Bootstrap intervals quantify evaluation variability over problems and samples, not training-run variability. Every claim is stated as a single-seed result unless the second matched seed pair (§4.1) is run.

---

## 2. Target Model & Exact Quantization Specification

### Base Model: `google/gemma-4-E4B-it` (revision `4ecc2ba6`)
All numbers in this subsection are read from the model's own `config.json` and from a `meta`-device instantiation, recorded in `manifests/gemma4_module_manifest.json` and `manifests/gemma4_tokenizer_contract.json`.
* **Architecture:** dense multimodal checkpoint, 7,941,100,832 parameters; **42 decoder layers**, hidden size 2,560, **262,144 vocabulary**, 35 sliding-window and 7 global attention layers, **18 cross-layer KV-sharing layers** (layers 24–41) with **`attention_k_eq_v: false`** (cross-layer KV sharing is not a unified K/V projection), Per-Layer Embeddings (PLE), vision and audio encoders, and **`final_logit_softcapping: 30.0`**.
* **KV-sharing layers have no key or value projection.** Layers 24–41 reuse the keys and values of an earlier layer and contain no `k_proj` / `v_proj` modules. The target set is therefore **258 linears, not $7 \times 42 = 294$**: `q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` × 42 and `k_proj`, `v_proj` × 24.
* **Wrapped set:** **258 decoder linears, 3,890,216,960 trainable parameters**, all under `model.language_model.layers`, every `in_features` (2,560, 2,048 or 10,240) divisible by 128, no bias. **0 fused projections, 0 manifest violations.** The LM head is tied to the input embedding.
* **Native Output Transformation (Mandatory):** Gemma 4 applies $z_{\text{final}} = 30.0 \cdot \tanh(z / 30.0)$ after the LM head. Every custom chunked forward/loss path MUST apply the native final normalization exactly once, `final_logit_softcapping: 30.0`, dtype casting, and causal shift.
* **Thinking Format:** triggered by the `<|think|>` control token (id 98) in the prompt; parse `<|channel>thought\n … <channel|> …` with `skip_special_tokens=False`. `<|channel>thought\n` encodes to `[100, 45518, 107]`, `<channel|>` to `[101]`. A completion with a repeated opener or closer is non-compliant.
* **Stop tokens:** `<eos>` 1, `<turn|>` 106, `<|tool_response>` 50 (the `generation_config.json` list `[1, 106, 50]`). The same list defines rollout termination and the loss mask. `<end_of_turn>` is not a token of this tokenizer.

### Compression Accounting (packed W3, $g = 128$, BF16 scales)
| Scope | Parameters | Bits per weight | Size | vs. BF16 |
|---|---|---|---|---|
| Decoder linears | 3,890,216,960 | **3.125** | 1.52 GB | **5.12×** |
| Text-only whole checkpoint | 7,468,911,616 | **9.29** | 8.68 GB | **1.72×** (~42% smaller) |
| Full multimodal checkpoint | 7,941,100,832 | **9.69** | **9.62 GB** | 1.65× |

The whole-checkpoint figures are dominated by the frozen PLE table (262,144 × 10,752 = 2.82B parameters at BF16), which is not quantized in this study. These are **theoretical storage numbers** for a packed format. Stage 1 trains and evaluates W3-grid weights stored physically as BF16, so **Stage 1 efficiency means token efficiency** (tokens per correct answer). Measured latency, memory and monetary savings are deferred to Stage 2B packed-weight benchmarks and are not claimed from Stage 1.

### Quantizer Contract (`quantization/ste.py`)
* **Grid:** Group-wise symmetric uniform **W3A16** (primary recovery regime; **W4A16** diagnostic baseline only):
  * Signed integer levels: $q_{\max} = 2^{b-1} - 1$, $q_{\min} = -q_{\max}$ ($b=3 \implies q \in \{-3,\dots,3\}$; exact zero preserved).
  * Group size $g = 128$ along **`dim=1` (`in_features`)** of `[out_features, in_features]` weights, with a hard assertion `in_features % group_size == 0`. FSDP2 `Shard(0)` row-sharding then never splits a group across ranks.
  * Dynamic absmax scale, accumulated in FP32, clamped, detached, then stored in BF16:
    $$s_g = \operatorname{detach}\!\left(\max\!\left(\frac{\max_{i \in g} |w_i|}{q_{\max}},\; 10^{-8}\right)\right)$$
  * Deterministic round-to-nearest-even (`torch.round`). The division uses the stored BF16 scale upcast to FP32, so codes are consistent with the scale that is saved:
    $$\hat{w}_i = Q(w_i) = s_g \cdot \operatorname{clip}\!\left(\operatorname{round}(w_i / s_g),\; q_{\min},\; q_{\max}\right)$$
  * **STE Surrogate:** Under dynamic absmax scaling $|w_i| \le q_{\max} s_g$ by construction, so the clipped STE is an **identity STE** ($\partial \mathcal{L}/\partial w_i = \partial \mathcal{L}/\partial \hat{w}_i$).
* **Zero-fused-projection gate.** Wrapping runs only on a manifest with no violation: no fused `qkv_proj` / `gate_up_proj`, no non-divisible target, no target sharing storage with another parameter (`quantization.wrap_decoder_linears`).
* **Exact serialization.** Codes are stored as `int8`, scales as BF16, and the snapped weight is exactly `codes * scales`. A SHA-256 over all codes and scales (`integrations.compute_weight_grid_checksum`) identifies a snapped policy.
* **Master Weights & Parameterization Consistency:**
  * Master shadow weights are initialized from the **original BF16 model** behind fake quantization and updated by `AdamWBF16`. RTN is used for controlled training; AWQ/GPTQ and official **Gemma 4 W4 QAT** are external deployment references only.
  * **Quantize & train ONLY** the 258 text-decoder projections. **Freeze** vision encoder, audio encoder, embeddings, PLE, RMSNorms, and the tied LM head.
  * **Strict Parameterization Consistency:** all controlled arms (Shared Warm-Start, Continued QAD, OPD, EOPD) use identical parameterization (full-weight STE; if VRAM forces quantization-aware adapters $W_{\text{eff}} = Q(W_{\text{base}} + BA)$, they apply to *all* arms from the start).
  * **Group-Size Lock:** lock $g=128$ vs. $g=64$ on `dev_math` PTQ *before* the Shared QAD warm-start. Never switch group size mid-study without re-running PTQ and warm-start.
* **Checkpoint Format & Effective-BPW Hygiene:** always distinguish (1) *master shadow checkpoint* (BF16, trainable), (2) *W3-grid BF16 checkpoint* (snapped emulation, physically BF16), (3) *packed W3 checkpoint* (true 3-bit storage), and (4) *W4 container holding W3 codes*. Report decoder-linear, text-only and multimodal sizes separately.
* **Dynamic-Grid Weight Telemetry:** log (a) integer code-flip rate, (b) group-scale change rate, and (c) $\|Q(W_{t+1}) - Q(W_t)\|_F / \|Q(W_t)\|_F$ (scale shifts alter effective weights even at 0% code flips).

---

## 3. Exact Mathematical Contracts (All Entropy & KL in Nats)

### 3.1 Complete Behavior-Policy Sampling Contract (Training vs. Evaluation)
* **OPD/EOPD Training Rollouts (Untruncated Full Support):** `temperature=1.0`, `top_p=1.0`, `top_k=disabled`, and **all** auxiliary logit processors disabled (`repetition_penalty=1.0`, `frequency_penalty=0.0`, `presence_penalty=0.0`, `min_p=0.0`, no logit bias, no structured-output constraints, no min-length EOS masking). Stop tokens `[1, 106, 50]`; the exact terminating token is recorded.
  * *Why training differs from evaluation:* truncating training rollouts with `top_p=0.95, top_k=64` zeroes tail support, invalidating both the conditional reverse-KL policy-gradient estimator and Yu & Wang's mismatch metric $D(c)$.
* **Trainer–engine parity gate.** Before every run, the trainer's and the rollout engine's sampling configuration and stop-token list are compared (`integrations.verify_sampling_and_stop_parity`); a difference in either blocks the run.
* **Standard Evaluation (Official Gemma 4 Defaults):** `temperature=1.0`, `top_p=0.95`, `top_k=64` (the model's `generation_config.json`).

### 3.2 Vanilla Reverse-KL OPD (Published Clipped Surrogate)
Let $c_t = (x, y_{<t})$ be a prefix generated by the frozen behavior policy $q_{\text{old}}$, $q_\theta$ the trainable student, and $p_T$ the frozen BF16 teacher. Gradients are stopped through sampled prefixes $y_{<t}$.
* **Detached sampled-token advantage (computed ONCE per rollout batch):**
  $$A_t = \operatorname{sg}\!\big[\ln p_T(y_t \mid c_t) - \ln q_{\text{old}}(y_t \mid c_t)\big]$$
* **Unclipped importance ratio and clipped surrogate (re-evaluated every optimizer step):**
  $$r_t(\theta) = \exp\!\big(\ln q_\theta(y_t \mid c_t) - \ln q_{\text{old}}(y_t \mid c_t)\big)$$
  $$\mathcal{L}_{\text{OPD}, t}(\theta) = -\min\!\Big(r_t A_t,\; \operatorname{clip}(r_t,\, 1-\epsilon,\, 1+\epsilon)\, A_t\Big) \equiv \max\!\Big(-r_t A_t,\; -\operatorname{clip}(r_t,\, 1-\epsilon,\, 1+\epsilon)\, A_t\Big)$$
  with $\epsilon = 0.2$. $r_t$ enters the first branch **unclipped**.
* **PPO epochs:** 1 or 2 passes over each rollout batch; the value is chosen on the Day-1 `dev_math` pilot, locked in `configs/locked_run.yaml`, and identical for OPD and EOPD.
* **Reduction and masking:** the mean over **all active completion tokens** in the batch (one global denominator, not a per-sequence mean). The mask is 1 from the first generated token through the first stop token, inclusive, so the **sampled stop token is supervised**; it is 0 on prompt, post-stop and padding positions, which contribute exactly zero loss and gradient.
* **Gradient clipping:** global norm 1.0.
* **Forbidden substitute.** Differentiating a bare scalar $\ln q_\theta(y_t\mid c_t) - \ln p_T(y_t\mid c_t)$ on sampled tokens is **not** a reverse-KL gradient and is never used: its gradient omits the score-function weight that the sampling of $y_t$ requires. The estimator above is the only OPD objective. (Qualified accuracy: the conditional score-function estimator is unbiased on fixed prefixes before PPO clipping, staleness, or multi-epoch reuse.)

### 3.3 Published Additive EOPD (Jin et al., ICML 2026, Eqs. 9–10)
$$\mathcal{L}_{\text{EOPD}, t}(\theta) = \mathcal{L}_{\text{OPD}, t}(\theta) + \alpha\,\mathbb{I}\!\left[H_T(c_t) > \tau\right]\,\mathcal{L}_{\text{FKL}, t}(\theta)$$
EOPD **adds** a forward-KL term; the reverse-KL OPD term is kept intact at every position, gated or not.
* **Full-Vocabulary Teacher Entropy (nats, computed BEFORE any truncation):**
  $$H_T(c_t) = -\sum_{v \in \mathcal{V}} p_T(v \mid c_t)\,\ln p_T(v \mid c_t)$$
* **Top-16 Teacher-Only Renormalization, Full-Vocabulary Student:** with $S_{16} = \operatorname{TopK}(p_T(\cdot \mid c_t), 16)$, renormalize **only the teacher** over $S_{16}$; $q_\theta$ stays a softmax over the **full 262,144 vocabulary**:
  $$\tilde{p}_T(v \mid c_t) = \frac{p_T(v \mid c_t)}{\sum_{u \in S_{16}} p_T(u \mid c_t)}, \qquad \mathcal{L}_{\text{FKL}, t}(\theta) = \sum_{v \in S_{16}} \tilde{p}_T(v \mid c_t)\,\ln\frac{\tilde{p}_T(v \mid c_t)}{q_\theta(v \mid c_t)}$$
  $q_\theta$ is never renormalized over $S_{16}$.
* **Locked Reduction & Masking:** both $\mathcal{L}_{\text{OPD}, t}$ and the gated $\alpha\,\mathbb{I}[H_T > \tau]\,\mathcal{L}_{\text{FKL}, t}$ are divided by the number of **active completion tokens** (the same global denominator as §3.2), not by the number of gated tokens.
* **Deterministic Calibration (`tau`, `alpha`):**
  * `tau`: the **85th percentile** of full-vocabulary teacher entropy on the disjoint `dev_math` prefix corpus (the published `0.8` nats is reported alongside as reference).
  * `alpha`: starts at `1.0`; steps down to `0.5` (and `0.25` only if still unstable) strictly on explicit instability in the dev pilot (non-finite loss/grad, >50% gradient clip rate over 20 consecutive steps, or >10 pp dev collapse)—never on negative cosine similarity alone. Frozen before sealed evaluation.
* **Mandatory logging (every step unless noted):** realized gate fraction; mean teacher entropy over gated, ungated and all active tokens; mean top-16 teacher mass at gated positions; both loss components; and, on a small fixed batch at a fixed interval, $\|\nabla \mathcal{L}_{\text{OPD}}\|_2$, $\|\nabla \mathcal{L}_{\text{FKL}}\|_2$, their ratio $R_g$, their cosine similarity, the gradient clip rate and the dynamic-grid weight telemetry.

### 3.4 Pre-LM-Head Chunking & Off-Policy QAD Teacher Cache
* **Pre-LM-Head Chunking:** never materialize full `[seq_len, 262144]` FP32 logit tensors (~2.15 GB per 2,048-token sequence per model). Decoder hidden states pass through the frozen LM head + native soft-cap in **256–512 token chunks** with a checkpointed per-chunk backward. A chunk with no gated position contributes an exact zero forward-KL sum.
* **QAD objective:** the top-$k$ teacher-renormalized forward KL of §3.3 with $k = 64$, on **teacher-generated prefixes**, averaged over active completion tokens. It is a top-$k$ renormalized forward KL and is never described as exact full-vocabulary QAD.
* **Deterministic coverage gate (on `dev_math`, BEFORE the Shared Warm-Start):** the 10th percentile of retained top-64 teacher mass on the 15% highest-entropy active tokens. If it is $< 0.95$, rebuild with **top-128** and keep the **same QAD target** across Shared Warm-Start and Continued QAD.
* **Trace generation and retention:** one trace per `train_math` prompt, sampled from the BF16 teacher under the §3.1 training sampling contract. **All teacher traces are retained regardless of correctness**, so the QAD target is the teacher's own distribution with no rejection-sampling bias; per-trace correctness, termination reason and length are logged as metadata and are not used to filter or weight the loss.
* **Cache schema (`data/teacher_cache.py`):** sharded `.safetensors` (or uncompressed `.npy`), memory-mapped, no pickle. Per shard: `token_ids` `int32` `[N_tokens]`; `completion_mask` `uint8`, `teacher_entropy` `float32`, `topk_mass` `float32` `[N_pred]`; `topk_logprobs` `float16`, `topk_indices` `int32` `[N_pred, k]`. A JSON manifest holds per-trace offsets and a SHA-256 per shard file.
* **Dataset manifests:** `manifests/dataset_splits_sha256.json` (pinned source revisions, split sizes, row indices and SHA-256 of `dev_math` and `train_math`) and `manifests/dedup_report.json`.

### 3.5 Optimizer, Schedule, Fair Tuning & Checkpoint Selection
* **Optimizer:** `AdamWBF16` — AdamW with FP32 moments and unbiased stochastic rounding on the BF16 write-back; one rounding generator per device. Under FSDP2 every rank seeds its generator with `seed + rank`, so ranks do not draw identical rounding noise.
* **Schedule:** cosine with linear warmup, `warmup_ratio = 0.05`. $\beta = (0.9, 0.95)$, $\epsilon_{\text{Adam}} = 10^{-8}$; learning rate and weight decay from the ranges in `configs/pilot.yaml`.
* **Fair tuning:** hyperparameters are tuned on `dev_math` only, with an **identical pilot budget** (same number of trials and same compute) for every arm. Values shared across arms by protocol (PPO clip, PPO epochs, batch geometry, schedule) are tuned once and applied to all.
* **Checkpoint selection:** the reported checkpoint of each arm is the **latest one at the matched compute cap**. No checkpoint is selected on the sealed test.
* **Archived milestones:** intermediate checkpoints at `[500, 1000, 1500, 2000]` training prompts, for secondary matched-step and matched-token comparisons alongside the primary matched-GPU-hour comparison.
* **Resume:** a checkpoint restores master weights, optimizer moments, rounding generators, schedule position, and the torch, Python and NumPy global RNG states; a resumed run reproduces a continuous run bit for bit on CPU.

### 3.6 Decode-Time Penalty Baseline (Lotfi et al., `arXiv:2606.00206v1`, Eq. 1, Table 8)
* **Intervention:** at every decoding step, for every token $v$ in the marker set $\mathcal{S}$, $z'_t(v) = z_t(v) - \lambda$; all other logits unchanged. Applied to the **W3A16 PTQ model**, with no training.
* **Marker list:** the verbatim 50 entries of the paper's Table 8, each a single word with a leading space (stored in `evaluation/lotfi_penalty.py`, checked against the paper text).
* **Gemma 4 token map (`data/gemma4_hesitation_tokens.json`):** 49 of the 50 leading-space forms are single Gemma 4 tokens. **Primary set:** these 49 ids (`verbatim_leading_space`). `_recheck` is two tokens and is excluded from every set. **Optional check:** the 141-id `all_variants` set (plain, leading-space and first-letter-case-flipped forms that are single tokens), calibrated on dev in the same way and reported as a sensitivity analysis, never as the headline baseline.
* **Calibration:** $-\lambda \in \{-1, -2, -3, -5\}$, selected on `dev_math` by minimum $T_C$; ties go to the smaller $|\lambda|$.
* **Order of operations:** the bias is applied to the raw (soft-capped) logits **before** temperature, top-$k$ and top-$p$, at every step of the generation (thought and answer).
* **Comparator:** the identical W3 PTQ model under the identical decode configuration (`temperature=1.0, top_p=0.95, top_k=64`) with no bias.

---

## 4. Experimental Matrix, Warm-Start & Compute Budget

### 4.1 Phased Experimental Matrix
* **Stage 1 — Phase 1 (Diagnostics & Free Baselines):** (0) BF16 Teacher, (1a) Official Gemma 4 W4 QAT (external reference), (1b) W4A16 RTN PTQ, (1c) W3A16 RTN PTQ (+ compatible AWQ/GPTQ reference if available), (1d) **W3A16 PTQ + decode-time penalty** (§3.6).
* **Stage 1 — Phase 2 (Core Matched-Budget Recovery):**
  * Train, persist, and independently evaluate **Shared QAD Warm-Start (`2a`)**.
  * **Fork Rule:** reset optimizer state and LR schedule at the fork while preserving the exact **master shadow weights** (never reconstruct master weights from snapped BF16 weights).
  * Branch into 3 equal **Total Accelerator-Hour** arms: **Continued QAD (`2b`)**, **Vanilla Reverse-KL OPD (`2c`, `R=1` rollout/prompt)**, and **Published Additive EOPD (`2d`, `R=1` rollout/prompt)**.
* **Reserve Compute Priority (strict order; never reordered after results are seen):**
  1. **Matched Random-Position Additive FKL:** the forward-KL term placed at uniformly random active positions, matching EOPD's realized selected-token fraction per rollout batch, the same $\alpha$, the same top-16 support and the same normalization. Tests entropy-specific placement.
  2. **Second matched OPD–EOPD seed pair** (both arms, never the winner only).
  3. **Decode-only complementarity checks:** OPD + penalty and EOPD + penalty, using the dev-calibrated $\lambda$ of §3.6 on the trained checkpoints; inference only, no training.
* **Stage 2C (contingent on further compute):** H2 (Verifier-Only GRPO & Hybrid OPD+GRPO) forked from `2a`, on-policy forward KL, or Branch-Selective EOPD.

### 4.2 Operational Warm-Start Stopping Rule (`2a`, Evaluated on `dev_math`)
Check all four criteria at fixed cumulative compute milestones (`2.5%`, `5.0%`, `7.5%`, `10.0%` of sprint budget):
1. Thinking-format compliance $\ge 90\%$
2. Final-answer extraction rate $\ge 85\%$
3. 8-gram repetition rate $< 40\%$, defined as **the fraction of completions containing at least one repeated 8-gram**, computed on completion token ids (`evaluation.compute_repetition_8gram_rate`)
4. `dev_math` accuracy $\ge \max(\text{W3 PTQ} + 5\text{ pp},\; 0.50 \times \text{BF16})$
* **Hard Cap:** 10% of sprint budget. If unmet at 10%, either halt or continue strictly under an explicitly documented *weak-initialization* branch (never silently change quantization group size without restarting baselines).

### 4.3 Reference Stage 1 Compute Budget & Contingency Tiers
* **Core Recovery (`R=1`, `P=2000`, `L=1536`, `G=2`, assumed `V=1200 tok/s`, `M=2.5x`):** $3.072\text{M}$ tokens/arm $\implies 1.422\text{ rollout GPU-h} \times 2.5 = 3.56\text{ GPU-h/arm} \implies \mathbf{10.7\text{ GPU-h}}$ across 3 matched arms.
* **Tiered Sealed `MATH-500` Evaluation (500 problems; `AIME 24–26` optional):** 26,000 completions ($\sim 39.9\text{M}$ tokens $\implies \mathbf{18.5\text{ GPU-h}}$ at baseline throughput); arms and sample counts in §6.1.
* **Reference 100 GPU-Hour Base Case:** Eng/smoke `10.0h` + Cache/dev/warm-start `12.0h` + Core recovery `10.7h` + Sealed eval `18.5h` + Min viable reproduction `6.0h` = **57.2 GPU-h essential**, **42.8 GPU-h (42.8%) reserve**. These are planning assumptions; §4.4 replaces `V` and `M` with measurements.
* **Stage 2 Funding Tiers (Post-Dec 10):**
  * **Stage 2A ($0 CPU, guaranteed if Stage 1 archives telemetry):** blinded 50–100 trajectory audit, paired bootstrap stats, figures, technical report, open-source release.
  * **Stage 2B (≤$40 personal budget):** selected OOD inference (`LiveCodeBench` or `GPQA-Diamond`) OR a consumer packed-weight deployment benchmark (the source of any latency or cost claim).
  * **Stage 2C (contingent on extra credits):** see §4.1.
* **Competition Credit Contingency:** CPU-only $\rightarrow$ reference quantizer, tests, synthetic verification; ~40 GPU-h $\rightarrow$ narrow QAD-vs.-OPD-vs.-EOPD study with reduced eval; 75–100 GPU-h $\rightarrow$ full v3.2 core; >100 GPU-h $\rightarrow$ add reserve items in §4.1 order.

### 4.4 Schedule & Day-1 Compute Rebalancing Gate
* **Hard checkpoint freeze: end of Day 6 (Dec 6, 2026).** No training step, hyperparameter change or checkpoint choice after the freeze. **Dec 7–9** are protected for sealed evaluation, bootstrap statistics and a clean-container reproduction. **Submission deadline: Dec 10, 2026, 9:00 AM PST**; the exact time is confirmed against the Track Rules on Day 1 and recorded in `configs/locked_run.yaml`.
* **Day-1 Compute Rebalancing Gate (before any main recovery arm is launched).** On the assigned GPUs, measure on a full synchronous cycle at the planned batch geometry:
  1. optimizer-step wall time;
  2. rollout throughput (tokens/s) under the training sampling contract;
  3. weight-sync and cache-reset overhead per cycle;
  4. full-step peak VRAM, both allocated and reserved, per device.
  From these, recompute GPU-hours per arm for `P = 2000` prompts and for the 26,000-completion sealed evaluation.
* **Rebalancing rule (applied once, on Day 1, before sealed access):**
  1. If the measured core recovery cost exceeds the planned 10.7 GPU-h, draw the difference from the 42.8% reserve until every arm reaches `P = 2000` prompts.
  2. The **minimum useful training exposure is 1,000 prompts per arm** (the second archived milestone). If it cannot be reached for all three arms within essential plus reserve compute, the study falls back to the ~40 GPU-h contingency tier of §4.3, declared before sealed access.
  3. The primary comparison is never thinned: OPD and EOPD keep `n = 8` on all 500 problems. Reserve drawn for recovery is removed from the lowest-priority reserve item first (§4.1, item 3, then 2, then 1).
  4. The resulting budget, the measured timings, the VRAM table and the fallback actually taken are written into `configs/locked_run.yaml` and frozen before the main runs.

---

## 5. Synchronous-First Systems Loop, Policy Audit & 10-Test Gate

### 5.1 Synchronous-First Execution Cycle
Start strictly **synchronous** (no async staleness during initial validation):
`1. Generate (snapped W3 policy v) -> 2. Score (frozen teacher + behavior log-probs) -> 3. Optimize (master shadow weights) -> 4. Quantize onto W3 grid -> 5. Drain requests, sync weights (NCCL) + reset_prefix_cache() -> 6. Verify Policy Consistency -> 7. Next rollout.`
No generation request may be in flight across a version swap.

### 5.2 Four-Path Policy Consistency Audit
1. `Shadow weights v -> Quantized trainer reference v` (exact code & scale reconstruction).
2. `Quantized trainer v -> Rollout engine v` (same version id; identical weight-grid SHA-256 on both sides; sampled-token log-prob MAE, top-$k$ overlap, periodic full-vocab reference KL on a small probe, and Yu & Wang step mismatch $d_n$ judged against calibrated absolute + relative tolerances on repeated fixed probes—never a bare $2 D_{\text{initial}}$).
3. `KV / Prefix-Cache Invalidation Check`: `reset_prefix_cache()` clears all old-policy attention state, confirmed by re-scoring an identical prompt before and after a deliberate weight update against the trainer reference.
4. `Engine v -> Active rollout policy`: staleness = `0` and in-flight requests = `0` in synchronous mode.

The frozen teacher is checked separately: a SHA-256 over all teacher parameters is recorded at load and re-verified at every checkpoint milestone, together with the absence of any gradient on the teacher (`integrations.verify_frozen_teacher_checksum`).

### 5.3 Mandatory 10-Item Verification Gate (Before Main GPU Spend)
1. **Zero-block finiteness:** all-zero weight groups remain finite (no `NaN`/`Inf`).
2. **Exact grid membership:** quantized outputs lie strictly on `[-3, 3] * scale` (exact).
3. **Analytical STE surrogate test (NO finite differences):** verify forward against an independent quantizer; inject a known upstream gradient and confirm the backward is the exact analytical identity STE.
4. **FSDP2 `dim=1` sharding parity:** single-GPU vs. FSDP2 `Shard(0)` logits match within calibrated float tolerance.
5. **Native Gemma forward & chunked gradient parity:** compare chunked pre-LM-head loss, **full parameter gradients**, and **one optimizer step** against the **unmodified native Hugging Face Gemma forward pass** (preserving `final_logit_softcapping: 30.0`). *Toy CPU requirement:* random-weight toy logits sit near $\pm 1.5$ where $30\tanh(x/30) \approx x$, so CPU parity uses a low soft-cap (`cap=0.5`) or scaled logits (`|z| ~ 45`) to force saturation; re-verified on real weights on GPU. Includes the **single-norm guard**: on post-norm hidden states the loss is called with `final_norm=None`, and applying the norm twice must fail parity.
6. **Frozen teacher & sampler distribution contract:** teacher receives strictly `None`/zero gradients; a toy-vocab sampler test confirms the rollout sampling distribution matches the PPO denominator exactly.
7. **Exact loss masking:** prompt, padding, and post-stop tokens contribute strictly `0` loss/gradient; the sampled stop token contributes non-zero gradient.
8. **Sync, version & KV-cache invalidation:** exact `version_id`, exact code/scale and checksum match, zero stale KV cache after a deliberate weight update, zero in-flight requests, and calibrated $d_n$ tolerance.
9. **Update & checkpoint resume:** one step moves master weights + dynamic-grid metrics; save/resume preserves optimizer, all RNG states (torch, Python, NumPy, rounding generators) and quantized state.
10. **Export idempotence:** export snapped checkpoint -> reload *without* unintended requantization -> verify exact codes/scales and native forward logit agreement.

Items 1–3, 5 (toy), 6, 7, 8 (reference engine), 9 and 10 pass on CPU. Items 4, 5 on real weights, and 8 against the live engine are Day-1 GPU checks.

### 5.4 Competition Path: Minimal Documented Halo Patch
The **required competition path** runs the recovery arms through Halo (commit `99d71e5`) with a minimal patch, each change documented in the repository and listed in the submission:
1. **Dense Gemma 4 sync.** Halo registers `gemma4` as an MoE family and refuses weight sync for a checkpoint without routed experts (`_reject_stock_tree`). The patch lifts that refusal for dense `gemma4`, whose decoder parameters are ordinary named parameters.
2. **Snap before sync.** In `_send_dense_weights`, each wrapped weight is replaced **out of place** by its snapped BF16 value in the copy that is sent; the trainer's master weights are never modified. Names, shapes and dtype are unchanged.
3. **Explicit cache reset.** `reset_prefix_cache()` is called in `end_engine_update`, after the new weights are loaded and before generation resumes.
4. **Single final norm.** Halo's backbone returns post-norm hidden states, so the chunked losses are called with `final_norm=None`.

The wrapper is applied after Halo's freeze setup and before trainer construction, with `allowed_target_prefixes=("model.language_model",)`. A **standalone synchronous loop** using this repository's reference engine is a strictly non-competition fallback: results obtained with it are labelled as such and are not submitted as the competition entry.

---

## 6. Statistical Decision Rules, Behavioral Taxonomy & Archived Telemetry

### 6.1 Endpoints, Evaluation Arms & the Six-Outcome Decision Rule

**Evaluation arms (sealed MATH-500, 500 problems, standard evaluation sampling):**
| Samples per problem | Arms | Completions |
|---|---|---|
| `n = 8` | BF16 teacher, W3 PTQ + decode-time penalty, Continued QAD, Vanilla OPD, Published EOPD | 20,000 |
| `n = 4` | W3 PTQ, Shared QAD warm-start | 4,000 |
| `n = 2` | Official Gemma W4 QAT, W4 PTQ | 2,000 |

**Pass@k** uses the unbiased estimator $\widehat{\text{Pass@}k} = 1 - \binom{n-c}{k}/\binom{n}{k}$ and is reported only for $k \le n$: **Pass@8 strictly on `n = 8` arms**; Pass@1/2/4 on `n = 4` arms; Pass@1/2 on `n = 2` arms. Arms with different $n$ are compared only at a $k$ both support.

**Primary scientific endpoint:** $\Delta = \text{Pass@8}_{\text{EOPD}} - \text{Pass@8}_{\text{OPD}}$ on full MATH-500.

**Primary practical endpoint:** the cost ratio $R = T_{C,\text{EOPD}} / T_{C,\text{OPD}}$ with **tokens per correct answer**
$$T_C = \frac{\sum_{i,j} L_{ij}}{\sum_{i,j} Y_{ij}},$$
where $L_{ij}$ is the number of generated tokens of attempt $j$ on problem $i$ (thought and answer, through the stop token or the generation cap) and $Y_{ij} \in \{0,1\}$ its correctness. **Every attempt counts in the numerator**, including incorrect, malformed, non-compliant and truncated ones. If an arm has no correct answer, $T_C = \infty$. In a bootstrap resample, $R = \infty$ when only EOPD has none, $R = 0$ when only OPD has none, and $R$ is undefined when both have none; undefined draws are counted and treated as $+\infty$ for percentiles.

**Tokens to first success (secondary, reported separately from $T_C$):** for a solved problem, the summed length of its attempts up to and including the first correct one, in sampling order. This is an **oracle** quantity—stopping there presumes a verifier. The number of solved problems and the token overhead of unsolved problems are reported beside it and never folded into the mean. The **deployable** cost, without a verifier, is $T_C$.

**Cost scopes:** (a) tokens per correct (behavioral, Stage 1), (b) snapped-BF16 GPU-seconds per correct (emulation), (c) packed-weight GPU-seconds per correct (physical, Stage 2B). Only (a) supports a Stage 1 efficiency claim.

**Secondary endpoints:** average per-attempt accuracy; answer abandonment rate; repetition and truncation rates; local token entropy; unseen-text `bpb`; and diversity, reported as two separate quantities:
* *Answer diversity:* number of distinct normalized final answers per problem.
* *Correct-solution strategy diversity:* pairwise solution similarity and strategy clusters among **correct** samples, controlling for the number correct $c$: computed on problems with $c \ge 2$ in both arms, on exactly 2 correct samples per arm drawn with a fixed seed, so the measure cannot grow merely because an arm has more correct samples.

**Joint decision rule.** Paired per-problem bootstrap 95% percentile CIs (10,000 resamples over problems, all `n = 8` completions of a drawn problem kept, the same draw applied to both arms) for $\Delta$ and $R$. Accuracy equivalence band: $\pm 2.0$ pp (frozen). Efficiency equivalence band: $[0.90,\, 1.10]$. Because a 95% two-sided interval inside a band is equivalent to two one-sided 2.5% tests against its edges, the band conditions are TOST conditions. Rules are applied **in this order and the first match wins**, which makes the six outcomes mutually exclusive and exhaustive (`evaluation.classify_joint_ci_outcome_detailed`):

| # | Outcome | Condition |
|---|---|---|
| 1 | `training_engineering_failure` | broken invariant or optimization collapse (below) |
| 2 | `positive_joint_effect` / `accuracy_gain_non_inferior_cost` | $\Delta_{\text{low}} > 0$ **and** $R_{\text{high}} \le 1.10$ |
| 3 | `negative_accuracy_effect` | $\Delta_{\text{high}} < 0$ |
| 4 | `mixed_trade_off` | $\Delta_{\text{low}} > 0$ **and** $R_{\text{high}} > 1.10$ |
| 5 | `positive_joint_effect` / `equivalent_accuracy_efficiency_gain` | $-2.0 \le \Delta_{\text{low}}$ **and** $\Delta_{\text{high}} \le 2.0$ pp **and** $R_{\text{high}} < 0.90$ |
| 6 | `practical_equivalence` | $-2.0 \le \Delta_{\text{low}}$, $\Delta_{\text{high}} \le 2.0$ pp, $R_{\text{low}} \ge 0.90$ **and** $R_{\text{high}} \le 1.10$ |
| 7 | `inconclusive` | everything else, including intervals that straddle $0.90$, $1.10$ or $\pm 2$ pp, and undefined bounds |

* Seven ordered rules yield six outcomes: `positive_joint_effect` has two subtypes (rules 2 and 5).
* Band edges are inclusive; $R_{\text{high}} < 0.90$ is strict.
* **A significant Pass@8 loss is always `negative_accuracy_effect`.** Rules 2–4 remove every $\Delta$ interval that excludes zero before the equivalence rules are reached, so rules 5 and 6 apply only when $\Delta_{\text{low}} \le 0 \le \Delta_{\text{high}}$. An interval such as $[-1.5, -0.5]$ pp is outcome 3 whatever the efficiency.
* **The subtype of rule 5 is an efficiency gain at equivalent accuracy. It is never reported as a Pass@8 gain.**
* An undefined bound never produces a claim, except that $\Delta_{\text{high}} < 0$ alone establishes outcome 3.

**Power note.** With 500 problems and a 20% discordance rate between the arms' per-problem Pass@8 indicators, the standard error of $\Delta$ is $\sqrt{0.20/500} = 2.0$ pp and the 95% half-width is about **±3.92 pp**. At that discordance the $\pm 2$ pp band cannot be met (the interval is 7.8 pp wide); equivalence is attainable only below roughly 5% discordance. `practical_equivalence` and the rule-5 subtype are therefore demanding outcomes, and `inconclusive` is a likely and acceptable result. No completions are added after the fact to change it.

**Sealed-test access lock.** Sealed completions are generated once per arm, after the Day-6 freeze, from the frozen checkpoint and the frozen decode configuration. No hyperparameter, checkpoint or prompt decision is made after the first sealed access. A rerun is permitted only for a documented infrastructure failure (crash, corrupted output), with identical seeds, and the original partial outputs are retained and disclosed.

**Failed-run handling.** An arm is a `training_engineering_failure` if any §5.3 invariant breaks during its run, if loss or gradients become non-finite, or if `dev_math` accuracy falls more than 10 pp below the warm-start. It may be rerun **once** from the shared warm-start with the same seed after a documented fix; the failure and the fix are reported. A second failure is final.

**Multiplicity.** There is one confirmatory decision: the six-outcome rule on the pair $(\Delta, R)$ for EOPD vs. OPD. The two endpoints are tested jointly, so no alpha is split between them. Every other comparison and every secondary endpoint is descriptive, reported with unadjusted 95% CIs and labelled exploratory; none can upgrade or override the primary outcome.

### 6.2 Multi-Label Overthinking Taxonomy, Blinded Audit & Archived Telemetry
"Overthinking" is used as an operational label for the behaviors below, measured on generated text; it carries no claim about internal states.
* **Five Overlapping Categories (multi-label with event positions):** (1) `repetition_loop` (`loop_start_token_idx`), (2) `answer_abandoned` (`correct_intermediate_found` as a candidate conclusion, `first_correct_token_idx`), (3) `productive_correction`, (4) `redundant_verification`, (5) `truncated` (budget exhaustion), plus `annotator_confidence` (`high`/`medium`/`low`). Operational definitions and onsets are in §1 (H1b).
* **Label sources:** `auto_abandonment_v1` (Stage 1, automatic text heuristic) and Stage 2A manual blinded labels are stored and reported separately.
* **Blinded Stage 2A Manual Audit:** hide model identity on 50–100 trajectories stratified across methods, correctness, and lengths; account for oversampling weights; disclose single-annotator limits.
* **Mandatory Stage 1 Archived Telemetry (computed while GPUs are live):** for all sealed evals + a 100-problem diagnostic slice, archive `problem_id`, `trajectory_id`, `checkpoint_version`, `token_ids`, `teacher_entropy`, `teacher_logprob`, `student_logprob`, **conditional KL on designated prefixes**, `hesitation_marker_mass` (single-token proxy and multi-token phrase probability $p_T(a,b|c) = p_T(a|c)\,p_T(b|c,a)$, kept separate), `token_pos`, `termination_reason`, and `is_correct`.
* **Dataset Deduplication Honesty:** `train_math` (2,500 prompts) and `dev_math` (150 prompts) are drawn from the DeepScaleR preview set and deduplicated against `MATH-500` and `AIME 2024–2026` by exact, normalized and fuzzy 13-gram matching (`manifests/dedup_report.json`). They are described as *deduplicated under specified matching procedures*; paraphrased copies are not detected.

---

## 7. Three-Layer Config Architecture & Reproducibility Levels
* `configs/protocol.yaml` — immutable scientific protocol (frozen at v3.2).
* `configs/pilot.yaml` — allowed calibration bounds, Day-1 selection rules and the compute rebalancing gate (frozen at v3.2).
* `configs/locked_run.yaml` — exact hardware-calibrated values, frozen after Day-1 profiling and before main recovery.
* **Reproducibility Distinction:** report separately (1) *software reproduction* (clean install, tests, short run), (2) *evaluation reproduction* (reload saved checkpoints & verify scores), and (3) *training replication* (independent full training seed).
* Changes after the `preregistration-v3.2` tag are recorded as dated deviations with their reason; the tagged files are not edited.

---

## 8. Framing & Reporting Hygiene
* **What EOPD is.** EOPD adds a gated forward-KL term to the reverse-KL OPD loss. It does not replace reverse KL and is not described as "switching" divergence.
* **Language.** Model behavior is described by what is measured: token sequences, probabilities, lengths, repeated n-grams, changed answers. Marker tokens are "marker tokens"; no mental state is attributed to a model.
* **Related work boundary.** Self-distillation results from Base Labs are cited as related motivation only. Self-distillation uses a model's own outputs as the target; this study distills a W3 student toward a **frozen BF16 teacher**, and no equivalence between the two settings is claimed.
* **Efficiency language.** "Efficiency" in Stage 1 means tokens per correct answer on BF16-emulated W3 weights. Storage figures are theoretical; no speed, memory or cost saving is claimed before Stage 2B.
* **Decode-time baseline.** The penalty baseline is a re-mapping of a published token list onto a different tokenizer (49 of 50 entries), not a reproduction of the published numbers.
* **Seeds.** Single-seed limitation as stated in §1.
