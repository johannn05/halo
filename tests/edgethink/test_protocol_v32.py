"""Parity tests for the fields frozen in protocol v3.2.

Every value that v3.2 adds to ``configs/protocol.yaml`` and
``configs/pilot.yaml`` is checked against the code constant, the manifest or
the tokenizer contract it restates, and the headline numbers of
``docs/preregistration.md`` are checked against the same sources, so the
document, the configs and the code cannot drift apart unnoticed.
"""

from __future__ import annotations

import datetime
import json
import math
import re
from pathlib import Path

import yaml

import evaluation
import objectives
from evaluation import (
    DEFAULT_HESITATION_TOKEN_SET,
    HESITATION_TOKEN_SETS,
    LOTFI_LOGIT_BIAS_GRID,
    LOTFI_MARKER_COUNT,
    compute_repetition_8gram_rate,
    hesitation_penalty_token_ids,
    load_hesitation_token_map,
)
from integrations.policy_audit import EXECUTION_MODE
from quantization import compute_effective_bpw, derive_device_seed
from quantization import optim as optim_module
from quantization.ste import FROZEN_COMPONENTS, SCALE_CLAMP_MIN, TARGET_MODULES

REPO_ROOT = Path(__file__).resolve().parents[2]


def _cited_path(path: str) -> Path:
    """Resolve a path cited in the frozen documents.

    The documents were frozen in the prework repository, where the configs sat
    in ``configs/``. In the Halo competition repository they live in
    ``configs/edgethink/``; every other cited path is unchanged.
    """
    if path.startswith("configs/"):
        path = "configs/edgethink/" + path[len("configs/"):]
    return REPO_ROOT / path




def _yaml(name):
    with open(REPO_ROOT / "configs" / "edgethink" / name, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _json(name):
    return json.loads((REPO_ROOT / "manifests" / name).read_text(encoding="utf-8"))


PROTOCOL = _yaml("protocol.yaml")
PILOT = _yaml("pilot.yaml")
MODULE_MANIFEST = _json("gemma4_module_manifest.json")
TOKENIZER_CONTRACT = _json("gemma4_tokenizer_contract.json")
PREREG = (REPO_ROOT / "docs" / "preregistration.md").read_text(encoding="utf-8")


def test_protocol_version_and_model_revision():
    assert PROTOCOL["protocol_version"] == "3.2" == PILOT["pilot_version"]
    assert PROTOCOL["supersedes"] == ["3.0", "3.1"]
    assert PROTOCOL["primary_model"] == MODULE_MANIFEST["model"]["model_id"]
    assert PROTOCOL["primary_model_revision"] == MODULE_MANIFEST["model"]["revision"]
    assert PROTOCOL["primary_model_revision"] == TOKENIZER_CONTRACT["model"]["revision"]
    assert PROTOCOL["primary_model_revision"].startswith("4ecc2ba6")

    header = PREREG.splitlines()[0]
    assert "v3.2 Final" in header and "v3.1" not in header
    assert "preregistration-v3.2" in PREREG and "supersedes every earlier draft" in PREREG
    assert "`4ecc2ba6`" in PREREG


def test_architecture_block_matches_the_module_manifest():
    arch = PROTOCOL["architecture"]
    manifest_arch = MODULE_MANIFEST["architecture"]
    summary, wrap = MODULE_MANIFEST["summary"], MODULE_MANIFEST["wrap"]
    observed = {name: entry["observed"] for name, entry in MODULE_MANIFEST["verification"].items()}

    assert arch["text_decoder_prefix"] == manifest_arch["text_decoder_prefix"]
    assert arch["num_decoder_layers"] == observed["num_hidden_layers"] == 42
    assert arch["hidden_size"] == observed["hidden_size"]
    assert arch["vocab_size"] == observed["vocab_size"]
    assert arch["attention_k_eq_v"] is observed["attention_k_eq_v"] is False
    assert arch["num_kv_shared_layers"] == observed["num_kv_shared_layers"] == 18
    low, high = arch["kv_shared_layer_range"]
    assert list(range(low, high + 1)) == manifest_arch["kv_shared_layer_indices"]
    assert arch["wrapped_decoder_linears"] == wrap["num_wrapped_modules"] == 258
    assert arch["wrapped_decoder_linears"] == 5 * 42 + 2 * (42 - 18)
    assert arch["wrapped_decoder_linear_params"] == summary["decoder_linear_params"] == wrap["num_trainable_params"]
    assert arch["fused_projections"] == len(summary["fused_projections"]) == 0
    assert arch["manifest_violations"] == len(summary["violations"]) == 0
    assert arch["total_params"] == summary["total_params"]

    quant = PROTOCOL["quantization"]
    assert quant["target_modules"] == list(TARGET_MODULES)
    assert quant["frozen_components"] == list(FROZEN_COMPONENTS)
    assert quant["scale_clamp_min"] == SCALE_CLAMP_MIN
    assert quant["native_final_logit_softcapping"] == observed["final_logit_softcapping"]
    assert quant["native_final_logit_softcapping"] == objectives.FINAL_LOGIT_SOFTCAPPING
    assert (quant["bits"], quant["group_size"]) == (wrap["bits"], wrap["group_size"])
    assert quant["rounding"] == "round_to_nearest_even" and quant["scale_accumulation_dtype"] == "float32"

    # Compression numbers follow from the manifest's parameter counts.
    report = compute_effective_bpw(
        summary["decoder_linear_params"], summary["text_frozen_params"], summary["multimodal_frozen_params"],
        bits=quant["bits"], group_size=quant["group_size"],
    )
    assert arch["decoder_linear_bpw"] == report["decoder_linear"]["bpw"] == 3.125
    assert arch["text_only_checkpoint_bpw"] == round(report["text_only"]["bpw"], 2) == 9.29
    assert arch["multimodal_checkpoint_bpw"] == round(report["multimodal"]["bpw"], 2) == 9.69
    assert arch["multimodal_checkpoint_gb"] == round(report["multimodal"]["gb"], 2) == 9.62
    assert round(16 / report["decoder_linear"]["bpw"], 2) == 5.12
    assert round(16 / report["text_only"]["bpw"], 2) == 1.72
    assert round(100 * (1 - report["text_only"]["bpw"] / 16)) == 42
    assert round(16 / report["multimodal"]["bpw"], 2) == 1.65
    assert round(report["decoder_linear"]["gb"], 2) == 1.52 and round(report["text_only"]["gb"], 2) == 8.68
    text_params = summary["decoder_linear_params"] + summary["text_frozen_params"]

    # The same numbers as printed in the pre-registration.
    for number in (
        f"{summary['decoder_linear_params']:,}",
        f"{summary['total_params']:,}",
        f"{text_params:,}",
        "**258 decoder linears",
        "**3.125**", "**5.12×**", "**9.29**", "**1.72×**", "**9.69**", "**9.62 GB**", "1.52 GB", "8.68 GB",
        "0 fused projections, 0 manifest violations",
        "layers 24–41",
    ):
        assert number in PREREG, number
    assert 262144 * 10752 == 2_818_572_288 and "2.82B" in PREREG


def test_stop_tokens_and_sampling_contract():
    stop_ids = PROTOCOL["sampling"]["stop_tokens_generation_config"]
    assert stop_ids == TOKENIZER_CONTRACT["eos_token_ids"]["generation_config.json"] == [1, 106, 50]
    assert stop_ids == [entry["id"] for entry in TOKENIZER_CONTRACT["stop_tokens"]]
    assert TOKENIZER_CONTRACT["pad_token_id"] not in stop_ids
    assert "`[1, 106, 50]`" in PREREG

    training = PROTOCOL["sampling"]["training_opd"]
    objectives.validate_training_sampling_config(training)
    evaluation_sampling = PROTOCOL["sampling"]["evaluation"]
    defaults = TOKENIZER_CONTRACT["generation_defaults"]
    assert {k: evaluation_sampling[k] for k in ("temperature", "top_p", "top_k")} == {
        k: defaults[k] for k in ("temperature", "top_p", "top_k")
    }
    assert PROTOCOL["objectives"]["supervise_sampled_stop_token"] is True
    assert PROTOCOL["objectives"]["loss_reduction"] == objectives.LOSS_REDUCTION
    assert PROTOCOL["objectives"]["eopd"]["formulation"] == "additive_jin_2026_eq9_eq10"
    assert "Eqs. 9–10" in PREREG and "their Eq. 8" in PREREG


def test_statistical_rule_fields():
    ev = PROTOCOL["evaluation"]
    assert ev["efficiency_equivalence_ratio_lb"] == evaluation.EFFICIENCY_EQUIVALENCE_LB == 0.90
    assert ev["efficiency_non_inferiority_ratio_ub"] == evaluation.EFFICIENCY_NON_INFERIORITY_UB == 1.10
    assert ev["practical_equivalence_delta_pp"] == evaluation.PRACTICAL_EQUIVALENCE_DELTA_PP == 2.0
    assert ev["joint_outcomes"] == list(evaluation.JOINT_OUTCOMES)
    assert ev["positive_joint_effect_subtypes"] == list(evaluation.POSITIVE_SUBTYPES)
    assert ev["checkpoint_selection"] == "latest_at_matched_compute_cap"
    for name in (*evaluation.JOINT_OUTCOMES, *evaluation.POSITIVE_SUBTYPES):
        assert f"`{name}`" in PREREG, name

    # The power note: 500 problems at 20% discordance.
    half_width_pp = 100 * 1.96 * math.sqrt(0.20 / 500)
    assert round(half_width_pp, 2) == 3.92 and "±3.92 pp" in PREREG
    # Discordance at which the 95% interval just fits the +/-2 pp band.
    assert round(100 * 500 * (0.02 / 1.96) ** 2, 1) == 5.2

    # Completions per tier, as tabulated in section 6.1.
    tiers = ev["tiered_math500_samples"]
    completions = 500 * (8 * len(tiers["n8_arms"]) + 4 * len(tiers["n4_arms"]) + 2 * len(tiers["n2_arms"]))
    assert completions == 26_000 == PILOT["day1_compute_rebalancing_gate"]["planning_assumptions"]["sealed_eval_completions"]
    assert {"vanilla_opd", "published_eopd"} <= set(tiers["n8_arms"]) and len(tiers["n8_arms"]) == 5

    h1a = PROTOCOL["behavioral_h1a"]
    assert h1a["h1a_concentration_top_pct"] == evaluation.H1A_CONCENTRATION_TOP_PCT == 15.0
    assert h1a["h1a_concentration_top_pct"] == objectives.QAD_COVERAGE_HIGH_ENTROPY_TOP_PCT
    assert h1a["entropy_bins"] == evaluation.H1A_NUM_BINS
    assert h1a["prefix_populations"] == ["teacher_generated", "student_generated"]
    h1b = PROTOCOL["behavioral_h1b"]
    assert h1b["auto_label_source"] == evaluation.AUTO_ABANDONMENT_LABEL_SOURCE
    assert h1b["pre_onset_lookahead_tokens"] == evaluation.PRE_ONSET_LOOKAHEAD_TOKENS
    assert len(h1b["nested_models"]) == 4


def test_cache_retention_and_repetition_definition():
    assert PROTOCOL["qad_cache"]["qad_trace_retention"] == "all_teacher_traces"
    assert PROTOCOL["qad_cache"]["default_top_k"] == objectives.QAD_DEFAULT_TOP_K
    assert PROTOCOL["qad_cache"]["fallback_top_k"] == objectives.QAD_FALLBACK_TOP_K
    assert "All teacher traces are retained regardless of correctness" in PREREG

    definition = PROTOCOL["warm_start"]["repetition_8gram_rate_definition"]
    assert definition == "fraction_of_completions_with_repeated_8gram"
    looping, clean = list(range(10)) * 3, list(range(40))
    stats = compute_repetition_8gram_rate([looping, clean, clean, clean])
    assert stats["repetition_8gram_rate"] == stats["num_looping_completions"] / stats["num_completions"] == 0.25
    assert stats["mean_repeated_ngram_ratio"] != stats["repetition_8gram_rate"]

    splits = PROTOCOL["splits"]
    for key in ("split_manifest", "dedup_report"):
        assert (REPO_ROOT / splits[key]).exists()


def test_decode_time_penalty_spec_matches_the_token_map():
    spec = PROTOCOL["lotfi_penalty"]
    token_map = load_hesitation_token_map(REPO_ROOT / spec["token_map"])
    assert spec["marker_count"] == LOTFI_MARKER_COUNT == token_map["num_markers"] == 50
    assert spec["primary_token_set"] == DEFAULT_HESITATION_TOKEN_SET
    assert (spec["primary_token_set"], spec["optional_token_set"]) == HESITATION_TOKEN_SETS
    assert spec["primary_token_set_size"] == len(hesitation_penalty_token_ids(token_map, spec["primary_token_set"])) == 49
    assert spec["optional_token_set_size"] == len(hesitation_penalty_token_ids(token_map, spec["optional_token_set"])) == 141
    assert spec["excluded_multi_token_markers"] == [entry["marker"] for entry in token_map["multi_token_markers"]]
    assert spec["logit_bias_grid"] == list(LOTFI_LOGIT_BIAS_GRID) == PILOT["lotfi_penalty_calibration"]["logit_bias_grid"]
    assert spec["select_on"] == evaluation.LOTFI_SELECT_ON == PILOT["lotfi_penalty_calibration"]["select_on"]
    assert PILOT["lotfi_penalty_calibration"]["token_sets"] == list(HESITATION_TOKEN_SETS)
    assert "2606.00206" in spec["source"] and "Table 8" in spec["source"] and "Eq. 1" in spec["source"]
    assert spec["apply_before"] == "temperature_top_k_top_p" and spec["apply_over"] == "full_generation"
    assert spec["applied_to"] == "w3_ptq"
    assert "w3_lotfi_penalty" in PROTOCOL["evaluation"]["tiered_math500_samples"]["n8_arms"]


def test_schedule_and_day1_rebalancing_gate():
    schedule = PROTOCOL["schedule"]
    freeze = datetime.date.fromisoformat(schedule["checkpoint_freeze_date"])
    window = [datetime.date.fromisoformat(day) for day in schedule["sealed_evaluation_window"]]
    deadline = datetime.datetime.fromisoformat(schedule["submission_deadline_pst"])
    assert freeze == datetime.date(2026, 12, 6)
    assert window == [datetime.date(2026, 12, 7), datetime.date(2026, 12, 9)]
    assert deadline.date() == datetime.date(2026, 12, 10) and (deadline.hour, deadline.minute) == (9, 0)
    assert deadline.utcoffset() == datetime.timedelta(hours=-8)
    assert freeze < window[0] <= window[1] < deadline.date()
    assert schedule["competition_path"] == "halo_minimal_patch"
    assert schedule["non_competition_fallback"] == "standalone_synchronous_loop"
    assert f"`{schedule['halo_commit']}`" in PREREG
    assert len(PROTOCOL["reserve_priority"]) == 3
    assert PROTOCOL["reserve_priority"][0] == "matched_random_position_additive_fkl"

    profiling = PILOT["hardware_profiling_required"]
    assert profiling["execution_mode"] == EXECUTION_MODE
    vram = profiling["full_step_vram_profile"]
    assert vram["record_peak_allocated_gb"] and vram["record_peak_reserved_gb"] and vram["per_device"]

    gate = PILOT["day1_compute_rebalancing_gate"]
    assert gate["required_before"] == "main_recovery_arms" and gate["apply_before_sealed_access"] is True
    assert gate["lock_into"] == "configs/locked_run.yaml"
    assert set(gate["measurements"]) == {
        "optimizer_step_seconds",
        "rollout_tokens_per_second",
        "sync_and_cache_reset_seconds_per_cycle",
        "full_step_peak_vram_allocated_gb",
        "full_step_peak_vram_reserved_gb",
    }
    budget = gate["budget"]
    assert math.isclose(budget["essential_gpu_hours"] + budget["reserve_gpu_hours"], budget["reference_total_gpu_hours"])
    assert math.isclose(budget["reserve_fraction"], budget["reserve_gpu_hours"] / budget["reference_total_gpu_hours"])
    assert budget["reserve_fraction"] == 0.428
    # Section 4.3: 10.0 + 12.0 + 10.7 + 18.5 + 6.0 GPU-hours essential.
    assumptions = gate["planning_assumptions"]
    essential = 10.0 + 12.0 + assumptions["core_recovery_gpu_hours"] + assumptions["sealed_eval_gpu_hours"] + 6.0
    assert math.isclose(essential, budget["essential_gpu_hours"])
    # Section 4.3: 2,000 prompts x 1,536 tokens per arm on 2 GPUs at the assumed throughput and overhead.
    rollout_hours = assumptions["prompts_per_arm"] * assumptions["tokens_per_rollout"] / assumptions["rollout_tokens_per_second"] / 3600
    arm_gpu_hours = rollout_hours * assumptions["gpus"] * assumptions["training_overhead_multiplier"]
    assert round(arm_gpu_hours, 2) == 3.56 and round(3 * arm_gpu_hours, 1) == assumptions["core_recovery_gpu_hours"]

    opt = PILOT["optimization_ranges"]
    exposure = gate["training_exposure_prompts_per_arm"]
    assert exposure["target"] == max(opt["checkpoint_milestones_prompts"]) == assumptions["prompts_per_arm"]
    assert exposure["minimum_useful"] in opt["checkpoint_milestones_prompts"]
    assert exposure["minimum_useful"] < exposure["target"]
    assert len(gate["rebalancing_rule"]) == 4

    # Optimizer contract restated in section 3.5.
    assert opt["optimizer"] == "AdamWBF16" and opt["stochastic_rounding_generator"] == "per_device"
    assert opt["fsdp2_rank_seed_rule"] == "seed_plus_rank"
    seeds = {derive_device_seed(opt["primary_seed"] + rank, "cuda:0") for rank in range(8)}
    assert len(seeds) == 8  # distinct ranks draw distinct rounding noise on their own cuda:0
    assert opt["warmup_ratio"] == optim_module.DEFAULT_WARMUP_RATIO == 0.05
    assert opt["lr_schedule"] == optim_module.LR_SCHEDULE
    assert opt["ppo_clip_eps"] == objectives.DEFAULT_PPO_CLIP_EPS == 0.2
    assert opt["ppo_epochs_per_rollout"] == [1, 2] and opt["grad_clip_norm"] == 1.0
    assert opt["tuning_budget_rule"] == "identical_dev_only_pilot_budget_across_arms"


def test_preregistration_has_no_stale_or_dangling_references():
    # Every code symbol the document cites exists.
    import data
    import integrations
    import quantization

    modules = {"evaluation": evaluation, "objectives": objectives, "integrations": integrations,
               "quantization": quantization, "data": data}
    cited = set(re.findall(r"`(evaluation|objectives|integrations|quantization|data)\.([A-Za-z_0-9]+)`", PREREG))
    assert len(cited) >= 8
    for package, symbol in cited:
        assert hasattr(modules[package], symbol), f"{package}.{symbol}"

    # Every repository path the document cites exists (locked_run.yaml is created on Day 1).
    paths = set(re.findall(r"`((?:manifests|configs|data|docs|evaluation|quantization)/[A-Za-z0-9_./]+)`", PREREG))
    assert "manifests/gemma4_module_manifest.json" in paths
    for path in paths - {"configs/locked_run.yaml"}:
        assert _cited_path(path).exists(), path

    # Section numbers that code docstrings refer to are still present.
    for heading in ("### 3.2 ", "### 3.3 ", "### 3.4 ", "### 4.1 ", "### 4.2 ", "### 5.1 ", "### 5.2 ", "### 5.3 ",
                    "### 6.1 ", "### 6.2 ", "### 3.5 ", "### 3.6 ", "### 4.4 ", "### 5.4 "):
        assert heading in PREREG, heading
    assert "<end_of_turn>` is not a token" in PREREG
