# Halo 1.3.0 seam audit for Gemma EdgeThink

Read-only audit of this checkout at `e4048dd7cbbfbc71dacf58281fa0f9063675af9f` (Halo 1.3.0, `competition` branch),
written 2026-12-02 before any EdgeThink code touches Halo. No file under `halo/`, `scripts/training/`, `docker/` or
`tests/cpu|gpu|common` was changed.

**How it was checked.** Every line number below was read in this checkout. Nothing here was executed: this machine
has no Halo install (`whitehalo`/`halo` not importable, transformers 4.57.6 without Gemma 4 classes), so each
behaviour marked *derived* follows from reading the code, and is re-checked on GPU by
`scripts/edgethink/gate12_probe.py probe-model`.

## Findings that change the plan

1. **Halo 1.3.0 still refuses weight sync into dense Gemma 4 E4B**, at the config, before any load. A one-line spec
   change would lift it (§1.4). Not applied.
2. **Halo's push sends master weights, not snapped W3 weights.** It streams `named_parameters()` storage. Path A
   needs a snapping sender in our code (§1.5); the engine would otherwise roll out the unquantized shadow weights.
3. **No Halo client has a `reset_prefix_cache()` method.** vLLM's prefix cache is reset server-side by `/pause`
   (§2.6). The Gate 2 stale-KV check has to be behavioural.
4. **`entropy_coef` must be 0.0 for Gemma 4.** It is refused together with `use_chunked_grpo_logprobs`, which the
   262k vocabulary needs (§2.4).
5. **Offline GRPO (Path B) has no batch-scaled floored advantage.** `advantage_method` is one of five per-group
   methods, always recomputed at tokenization, and a dataset-supplied `advantage` column is dropped (§2.5).
6. **Halo's low-precision kernels cannot express W3.** They are block-scaled float formats only (§2.1).
7. **Halo's `AdamWBF16` keeps BF16 moments (6 B/param); ours keeps FP32 moments (10 B/param).** On 3.89B trainable
   parameters that is about 23.3 GB against 38.9 GB for weights plus moments (*derived arithmetic*, measured by
   `probe-model`).

## 1. Dense Gemma 4 refusal seam

### 1.1 The family spec

| Fact | Where |
|---|---|
| `GEMMA4 = MoEFamilySpec(model_types=("gemma4", "gemma4_text"), ...)`; sets `expert_layout`, `supports_fp32_non_ep_params=False`, `supports_routing_replay=False` and nothing else | `halo/models/moe/family_specs.py:208-215` |
| `synced_dense_towers: tuple[str, ...] = ()` is the field default, so `GEMMA4.synced_dense_towers == ()` | `family_specs.py:132-134` |
| The only family that sets it: `MISTRAL4 = MoEFamilySpec(model_types=("mistral4", "mistral3"), ..., synced_dense_towers=("ministral3",))` | `family_specs.py:353-362` (field at `:361`) |
| The GPU row that earned it: `tests/gpu/trainers/grpo/test_weight_push_exact.py --family mistral3` on Ministral 3 3B | comment at `family_specs.py:359-360` |

There is no `MISTRAL3` constant. `mistral3` is the composite spelling of the `MISTRAL4` spec, and `ministral3` is
the dense tower it admits.

### 1.2 The gate

| Step | Where |
|---|---|
| `_synced_dense_tower(config)`: true only when the text tower is **not** the root config and its `model_type` is in the root family's `synced_dense_towers` | `halo/trainers/grpo/rollout/weight_push.py:159-163` |
| `dense_tower_refusal(config, adapter_sync=False)`: returns `None` unless the config spells a MoE family and has no routed experts; then `None` only for a synced dense tower without adapter sync, else the refusal text | `weight_push.py:166-185` |
| `dense_tower_remedy`: `_TRAIN_OFFLINE` ("Train it offline: offline GRPO needs no server") unless the tower is synced | `weight_push.py:152-156, 188-190` |
| Config gate: `reject_unsyncable_config` calls `_reject_dense_tower_of_a_family_spelling` | `weight_push.py:304-319` (call `:318`, raise `:193-196`) |
| Model gate: `reject_unsyncable_model` → `_reject_engine_fit` → `_reject_stock_tree`, which raises the same refusal | `weight_push.py:391-401`, `:322-335`, `:199-216` |

*Derived* for `google/gemma-4-E4B-it` (root `gemma4`, text tower `gemma4_text`, no routed experts,
`has_routed_experts` at `halo/models/moe/config_fields.py:95-96`): `moe_family_spellings` is `{GEMMA4}`,
`_synced_dense_tower` is false, and both gates raise `ValueError`:

> model_type ['gemma4', 'gemma4_text'] is a spelling of the MoE family EPGemma4MoELayer, but this checkpoint has no
> routed experts: its gemma4_text text tower is dense, and no weight sync into a dense model under that spelling
> has been validated (agent-docs/infrastructure/rollout-servers.md#construction-gates). Online and environmental
> GRPO cannot train it. Train it offline: ...

### 1.3 Who calls the gate

| Caller | Where | When |
|---|---|---|
| Online GRPO script | `scripts/training/grpo/online.py:62, 135-140` | from `probe_checkpoint`, before datasets, load and server preflights |
| Environmental GRPO script | `scripts/training/grpo/environmental.py:121, 408-418` | same, with `adapter_sync` |
| On-policy trainer construction | `halo/trainers/grpo/on_policy.py:25, 179-184` | `reject_unsyncable_model` in `_finish_on_policy_init` |
| Engine adapter export | `halo/entrypoints/engine_adapter_export.py:42, 75, 166, 171` | `adapter_sync=True` only |

Nothing else reads `synced_dense_towers`: the only occurrences in `*.py` are `family_specs.py:134, 361` and
`weight_push.py:160, 163, 168`. `scripts/training/grpo/online.py`, `environmental.py`, `offline.py`,
`halo/trainers/grpo/rollout/push_parity.py` and `halo/trainers/grpo/on_policy.py` contain neither
`synced_dense_towers` nor `gemma4`.

`push_parity.py` is the first-push parity probe, not a gate on the family: `verify_first_push_parity` (`:88-114`)
compares trainer and engine log-probs on a 1,100-token counting row and warns, or raises under
`HALO_WEIGHT_SYNC_PARITY_PROBE=raise`, above a mean gap of 1.0 nats (`:26, :49-71`). Its own message names
"quantized trainers" as a case where the BF16 floor can exceed the bound (`:64-65`).

### 1.4 The change that would lift it (not applied)

`synced_dense_towers=("gemma4_text",)` on `GEMMA4` (`family_specs.py:208-215`) clears both gates for the composite
E4B checkpoint. What it also does:

- It admits every dense `gemma4_text` tower under a `gemma4` composite by type, not E4B alone.
- A bare text-only `gemma4_text` config stays refused, because `_synced_dense_tower` requires a composite
  (`weight_push.py:163`). `tests/cpu/models/test_mistral3_dense_towers.py:144-147` pins that bare case.
- `rollout_adapter_sync` stays refused (`weight_push.py:174-176`).
- Halo's rule for the field is "as both engines did in a GPU row" (`family_specs.py:132-133`). The honest order is
  Gate 2 first (`probe-sync`), then the spec line, a CPU test beside `test_mistral3_dense_towers.py`, and the doc
  line in `agent-docs/infrastructure/rollout-servers.md`.

### 1.5 The second seam: what the push sends

- `_dense_params` yields every `named_parameters()` entry that is not an EP expert (`weight_push.py:67-80`).
- `_send_dense_weights` sends `materialize_dtensor(lora_folded_data(param, folds))` under the parameter's own name
  (`weight_push.py:545-570`); `_HubForwarder` renames to hub keys (`:404-480`).
- `STEQuantizedLinear` replaces the `nn.Linear` module but keeps the parameter name `<path>.weight`, so hub keys are
  unchanged. Its `weight` is the **master shadow weight**. The engine must hold `codes * scales`.
- The seam is the sender: `WeightSyncSender` is a four-method protocol (`weight_push.py:55-64`), and the online
  trainer hands it over in `_distributed_sync_weights` (`halo/trainers/grpo/online.py:218-224`). A proxy in
  `integrations/halo/` that snaps the 258 wrapped names inside `update_named_param` and forwards the rest needs no
  Halo edit beyond installing it.
- The engine "answers 200 for a tensor its loader does not map and keeps the launch value" (`push_parity.py:60-61`),
  so hub-key acceptance must be proven by perturb-and-score, never by the HTTP status.

## 2. Native hooks

### 2.1 `halo/kernels/lowp/`

| Fact | Where |
|---|---|
| Precisions `bf16 / fp8 / fp4 / mxfp4`; formats `mxfp8 / mxfp4 / nvfp4`, all block-scaled float | `spec.py:9-14, 33-37` |
| STE fake-quant: `_FakeQuant`, `fake_quant(t, fmt, axis)` | `quantization.py:363-380` |
| `_fake_quant_contraction_axis`: a `DTensor` is quantized shard-locally and re-wrapped with `DTensor.from_local(..., run_check=False)` | `linear.py:18-24` |
| `LowPrecisionLinear.convert_` retypes in place and rejects an instance-level `forward` | `linear.py:36-58` (rejection `:48-55`) |
| Applied to dense MLP projections and MoE experts; attention q/k/v/o stay BF16 in training | `spec.py:16-18`; `halo/model_loading/parallel/lowp_compute.py:112-162` |

No integer symmetric grid, no group size 128 along `in_features`, no 7-level format. W3A16 comes from our
`quantization/` package. The two defensive behaviours at `linear.py:18-24` and `:48-55` are mirrored in
`quantization/ste.py` and `quantization/wrap.py`.

### 2.2 Teacher distillation (QAD path)

| Fact | Where |
|---|---|
| `DistributedTeacherDistillationTrainer` | `halo/trainers/distillation/teacher_distillation.py:98` |
| `compute_loss`; full-logits and chunked (projected) loss terms | `teacher_distillation.py:256, 303, 331, 360` |
| `reject_lowp_teacher`: refuses a teacher holding Halo low-precision modules | `teacher_distillation.py:85-96` |
| Divergences: `reverse_kl_loss`, `forward_kl_loss`, `generalized_jsd_loss`, `teacher_topk_log_probs`, `teacher_topk_loss`, `projected_divergence`, `masked_token_mean` | `halo/trainers/distillation/divergences.py:80, 87, 132, 161, 173, 280, 371` |
| Config: `distill_loss`, `distill_temperature`, `distill_jsd_beta`, `distill_topk`, `distill_alpha`, `apply_hard_labels`; `use_chunked_distillation_loss` | `halo/configs/distillation.py:276-326, 33-36` |

`reject_lowp_teacher` detects Halo's own converted modules. It does not know `STEQuantizedLinear`, so keeping the
BF16 teacher unwrapped is our responsibility.

### 2.3 On-policy distillation

`--use_sdpg` swaps `DistributedSDPGTrainer` into the online GRPO script (`scripts/training/grpo/online.py:122`).
`halo/trainers/distillation/opd_term.py:31-61` is a privileged pass of the **same** model with a beta schedule
(`:12`), read from signatures only. OPD/EOPD against a separate frozen BF16 teacher scoring student rollouts is our
`objectives/` code on top of Halo's rollout and sync, not a native Halo objective. Not read line by line.

### 2.4 Online GRPO

The config class is TRL's `GRPOConfig` (`scripts/training/grpo/online.py:5, 108`). `scale_rewards`, `beta`,
`entropy_coef` and `num_generations` are TRL fields; Halo adds the rest.

| Setting | Where | Note |
|---|---|---|
| `scale_rewards="batch"` | TRL field; honoured by `group_relative_advantages` at `halo/trainers/grpo/objective/advantages.py:169-208` | batch branch `:198-205`: `advantages / (std.clamp_min(std_floor) + STD_EPS)` |
| `scale_rewards_std_floor` | `halo/configs/grpo.py:145-152`, default 0.0, validated `:171-176` | applied in `_apply_std_floor_advantages`, `halo/trainers/grpo/online.py:312-330` |
| `drop_degenerate_groups` | `grpo.py:153-160`, default `False` | `online.py:355-381`; mask at `advantages.py:215-230` |
| `use_maxrl` | `grpo.py:134-144` | needs `scale_rewards: none`; we keep it `false` |
| `beta` (KL to the reference model) | TRL field | `online.py:126-131` warns when `beta != 0` without the old-logps recompute; `_clamp_kl_reference` at `:406` |
| `use_chunked_grpo_logprobs` | `grpo.py:349-361` | popped at `online.py:93`; applies `final_logit_softcapping` per `agent-docs/models/gemma4.md:74` |
| `entropy_coef` | TRL field | `halo/trainers/grpo/grpo_rules.py:38-42` **raises** when non-zero with `use_chunked_grpo_logprobs`; also refused at `halo/trainers/grpo/rounds/row_order.py:40-43` |
| Weight sync | `online.py:198-224` | `sync_trainer_weights` from `rollout/weight_push.py:652-676` |

Reward seam: the script builds reward functions from configured terms,
`build_trl_reward_functions(args.reward_terms, RLVR_GRADERS, ...)` (`scripts/training/grpo/online.py:212-214`).
`RLVR_GRADERS` holds `AccuracyTerm` and `FormatTerm` only (`halo/rewards/graders/verifiable.py:83`), and an unknown
term type raises `TypeError` (`halo/rewards/trl_reward_functions.py:73-98`). Our correctness-gated length reward
needs either a registered term and grader, or a launcher of our own that passes `reward_funcs` to the trainer
(`online.py:279-281`).

### 2.5 Offline GRPO (Path B)

| Fact | Where |
|---|---|
| `kl_beta`, default 0.0 | `halo/configs/grpo_offline.py:48-50`, validated `:125` |
| `advantage_method: Literal["z_norm", "minmax", "quantile_norm", "quantile_uniform", "robust"]`, default `quantile_norm` | `grpo_offline.py:52-58` |
| `drop_degenerate_groups` (exact ties and groups under two) | `grpo_offline.py:81-88` |
| `loss_type` `grpo / dapo / dr_grpo`; `policy_gradient_formulation` `prob_weighted / reinforce` | `grpo_offline.py:89-104` |
| Method validated against `GROUP_ADVANTAGE_METHODS` | `halo/trainers/grpo/offline/trainer.py:237-239` |
| Advantages computed per group at tokenization by `compute_group_advantages` | `halo/trainers/grpo/offline/group_rows.py:47, 71`; `objective/advantages.py:65` |
| The loss reads the stored column: `advantages = inputs["advantage"]` | `offline/trainer.py:352, 385` |

None of the five methods is a batch-scaled floored advantage; `z_norm` is a per-group z-score
(`advantages.py:22`). Path B therefore needs one of: a sixth method in `GROUP_ADVANTAGE_METHODS` (a Halo edit), or
rows whose `advantage` column we compute with `objectives.batch_normalized_grpo_advantages`.

**Settled 2026-12-02: the second route does not exist.** `tokenize_offline_grpo_rows` always calls
`compute_group_advantages(rewards_list, advantage_method, best_completion_emphasis)`
(`halo/trainers/grpo/offline/group_rows.py:47`) and builds the `advantage` column from its result (`:66-71`), and
`tokenize_offline_splits` maps with `remove_columns=dataset.column_names` (`:94`), so every input column, a
supplied `advantage` included, is dropped. The trainer reads `prompt`, `completions` and `rewards` only
(`:33-35`). Path B with batch-scaled floored advantages therefore needs either a change to Halo (a new entry in
`GROUP_ADVANTAGE_METHODS`, or a tokenizer that keeps a supplied column), or rewards transformed so that one of the
five per-group methods reproduces the intended advantage; the second has not been worked out.

### 2.6 Weight-sync clients

| Fact | Where |
|---|---|
| `update_named_param`, `abort_weight_update` | `halo/weight_sync/clients/base.py:652-664, 666-681` |
| Update open: verify identity and transport, `_quiesce` (POST pause), open session | `base.py:717-730, 786-796` |
| `end_engine_update(*, flushed)`: POSTs `CACHE_FLUSH_ENDPOINT` when not flushed and the endpoint is set, then closes the session | `base.py:737-745` |
| `CACHE_FLUSH_ENDPOINT` default `None`; SGLang sets `/flush_cache`; **vLLM does not override it** | `base.py:213`; `sglang.py:76` |
| `resume_engine`, `require_resumed` | `base.py:896-913` |
| vLLM: `ENGINE_RELEASE = "vLLM 0.32.0"`, `/pause` with `mode=keep`, `/resume`, `/start_weight_update`, `/finish_weight_update`, `SESSION_OPEN_UNLOADS_MODEL = True` | `halo/weight_sync/clients/vllm.py:56, 67-75` |
| vLLM serves `gemma4`: it is absent from `UNSERVABLE_MODEL_TYPES` | `vllm.py:118-129` |
| `score_completion_logprobs`: one `/v1/completions` prefill with `prompt_logprobs=0`, `temperature=0.0` | `vllm.py:379-403` |
| An interrupted update leaves the engine paused and unusable until restarted | `vllm.py:138-141`; `base.py:881-894` |

`reset_prefix_cache` appears once in the repository, in an image check: `docker/vllm/verify_image.py:290-327`
asserts that `/pause` with `mode=keep` and the default `clear_cache=True` resets the engine's prefix cache with
`reset_running_requests=True` (`:324`). So on vLLM the cache is cleared by the pause that opens every update, and
no client method does it afterwards. Gate 2 checks the effect: score a fixed probe, sync perturbed weights, score
again, and require the engine to follow the trainer.

Confident-position filter: `_PROMPT_LOGPROB_CONFIDENT = -1.0` and `_probe_prompt_logprobs` compare only positions
the whole row scores above it (`halo/trainers/grpo/rollout/engine_preflight.py:61, 746-761`), because Gemma 4's
BF16 log-probs "carry several nats of noise at low-probability tokens" (`agent-docs/models/gemma4.md:76`).
`probe-sync` uses the same threshold.

### 2.7 Optimizer

`halo/optimizers/adamw_bf16.py:388` (`AdamWBF16`), described as "BF16 master weights with stochastic rounding,
6 B/param" (`halo/configs/parallelism_arguments.py:86`). Ours (`quantization/optim.py`) keeps FP32 moments.
`probe-model` logs allocated and reserved peak VRAM for both.

## 3. `competition/submission.yaml`

State when audited: `base_commit: "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"` (`:42`), written by
`competition/setup.sh:328-344`, uncommitted until this commit. `track: ""` (`:26`), `final_review: false` (`:141`).
Every other field was at its template value.

| Requirement | Where |
|---|---|
| `schema: 1`; an unknown key outside `extra`, a quoted number or a YAML error makes the whole file unreadable | `:13-16` |
| `track` is one ID: `ft-gemma` for this entry | `:22-26` |
| `partner_tracks` from `modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle`; each must also appear under "Platforms used" in the writeup | `:28-31, 120-121` |
| `base_commit`: 40 lowercase hex characters, a Halo commit | `:39-42` |
| `run`: one command, `gpus` 1 to 8 (integer), `hardware` one of `H100 / H200 / B200 / B300 / RTX 6000 PRO`, `minutes` a number | `:56-61` |
| Rerun: clean checkout, public image, single node, no tokens, **installs nothing**, public data only, `--report_to=none`, scripts called through an interpreter | `:47-55` |
| "The same command runs on the base commit, so use only scripts and config keys that exist there" | `:50-51` |
| `result`: `baseline`, `value`, `repeats` (at least 3), `seed` as numbers; `points` for every measured point | `:70-82` |
| `finetune` (ft-* only): `checkpoint`, `recipe`, `command`, `dataset`, `dataset_code`, `generated_with`, `eval_command` (run on the base model and ours, 3 seeds), `eval_data`, `post` | `:104-115` |
| `final_review: true` only in the judged commit; it makes `writeup` required | `:130-141, 153-157` |
| `extra` values are quoted strings; name the model as `extra.model` | `:162-165` |

Open points for the manifest, none decided here:

- `:50-51` says the reproduce command also runs on the base commit. Our scripts do not exist there. How that rule
  applies to an `ft-*` entry (whose `eval_command` scores a base **model**, `:112`) should be confirmed with the
  organizers before the manifest is filled.
- The rerun installs nothing, so the eval must run with what the Halo 1.3.0 image ships. `sympy` and `math_verify`
  availability in the image is unverified; our grader falls back to string and rational matching without them, and
  the active backend must be the same for the base model and ours.
- `AGENTS.md` asks for two things before work: the Acknowledgment line in `competition/SUBMISSION.md` and
  `track` in the manifest. Both were empty when this audit was written and were recorded on 2026-12-02
  (`@johannn05`, `ft-gemma`, `extra.model: google/gemma-4-E4B-it`).
