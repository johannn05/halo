"""Wave G protocol: the G1/G0 recipe against Halo 1.3.0's declared config keys and Wave D's recipe, the schedule and
exposure rules, the screening numbers against the seed-0 score file, the memory accounting against the vLLM logs,
and the cost arithmetic."""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "edgethink"))

import wave_g_protocol as wg  # noqa: E402

PROTOCOL = json.loads(wg.PROTOCOL.read_text(encoding="utf-8"))
SOLVER = json.loads(wg.SOLVER_SPEC.read_text(encoding="utf-8"))
FIELDS = PROTOCOL["g1"]["halo_config"]["fields"]
BASE, EDGE = wg.load_wave_d_recipe()
DECLARED = wg.halo_declared_fields()


def _need(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"{path} is a local artifact not present here")
    return path


def test_the_protocol_checks_clean():
    assert wg.check(PROTOCOL) == []


def test_the_fields_are_exactly_the_wave_d_recipe_keys():
    assert set(FIELDS) == set(BASE)
    assert len(FIELDS) == 38


@pytest.mark.parametrize(
    ("key", "owner"),
    [
        ("conversation_field", "ConversationRenderArguments"),
        ("train_on_completions_only", "ConversationRenderArguments"),
        ("assistant_message_template", "ConversationRenderArguments"),
        ("dataset", "CommonScriptArguments"),
        ("tools_field", "CommonScriptArguments"),
        ("chat_template", "CommonScriptArguments"),
        ("force_chat_template", "CommonScriptArguments"),
        ("bf16_optimizer", "ParallelismArguments"),
    ],
)
def test_halo_declares_the_halo_owned_keys(key, owner):
    assert FIELDS[key]["declared_by"] == f"halo:{owner}"
    assert key in DECLARED[owner]
    # Each also reaches the classes the SFT script parses into.
    parsed = DECLARED["SFTScriptArguments"] | DECLARED["ParallelismArguments"]
    assert key in parsed


def test_every_other_key_is_upstream_and_not_a_halo_field():
    halo_owned = {key for key, entry in FIELDS.items() if entry["declared_by"].startswith("halo:")}
    halo_fields = DECLARED["SFTScriptArguments"] | DECLARED["ParallelismArguments"] | DECLARED["ModelArguments"]
    for key in set(FIELDS) - halo_owned:
        assert key not in halo_fields, f"{key} is declared in halo/configs; its owner must say halo:"
        assert FIELDS[key]["declared_by"].split(":")[0] in {"trl", "transformers"}


def test_a_mislabelled_owner_is_caught():
    broken = copy.deepcopy(PROTOCOL)
    broken["g1"]["halo_config"]["fields"]["learning_rate"]["declared_by"] = "halo:SFTScriptArguments"
    assert any("learning_rate" in problem for problem in wg.check(broken))


def test_a_new_undeclared_key_is_caught():
    broken = copy.deepcopy(PROTOCOL)
    broken["g1"]["halo_config"]["fields"]["warmup_ratio"] = {"declared_by": "transformers:TrainingArguments"}
    assert wg.check(broken)


def test_upstream_fields_where_trl_is_importable():
    trl = pytest.importorskip("trl")
    import dataclasses

    names = {f.name for f in dataclasses.fields(trl.SFTConfig)} | {f.name for f in dataclasses.fields(trl.ModelConfig)}
    for key, entry in FIELDS.items():
        if not entry["declared_by"].startswith("halo:"):
            assert key in names


def test_unchanged_values_are_wave_ds_and_the_changed_ones_are_the_proposal():
    for key, entry in FIELDS.items():
        if entry["changed_from_wave_d"]:
            assert entry["wave_d_value"] == BASE[key]
        elif "set by the driver" not in str(entry["value"]):
            assert entry["value"] == BASE[key], key
    assert FIELDS["learning_rate"]["value"] == 2.0e-06
    assert FIELDS["per_device_train_batch_size"]["value"] * FIELDS["gradient_accumulation_steps"]["value"] == 8
    assert (FIELDS["seed"]["value"], FIELDS["weight_decay"]["value"], FIELDS["max_length"]["value"]) == (42, 0.0, 9216)
    assert FIELDS["bf16_optimizer"]["value"] is True and FIELDS["save_only_model"]["value"] is False
    assert PROTOCOL["g1"]["edgethink_block"] == EDGE and EDGE["mask_assistant_header"] is True


def test_halo_config_builds_the_wave_g_recipe():
    config = wg.halo_config(BASE, 200, learning_rate=2.0e-6)
    assert set(config) == set(BASE)
    assert (config["max_steps"], config["warmup_steps"], config["save_steps"], config["eval_steps"]) == (200, 15, 100, 40)


def test_schedule_and_composition_rules():
    assert wg.schedule(200)["warmup_steps"] == 15 and wg.schedule(150)["warmup_steps"] == 11
    for steps in range(150, 201, 10):
        plan = wg.schedule(steps)
        assert steps % plan["eval_steps"] == 0 and plan["pause_step"] == steps // 2
        assert PROTOCOL["g1"]["schedule_by_steps"][str(steps)] == plan
    with pytest.raises(ValueError):
        wg.schedule(155)
    with pytest.raises(ValueError):
        wg.steps_for(599)
    assert wg.composition(600) == {"steps": 150, "total_rows": 1200, "new_rows_used": 600, "replay_rows": 600}
    assert wg.composition(800) == {"steps": 200, "total_rows": 1600, "new_rows_used": 800, "replay_rows": 800}
    assert wg.composition(1200)["new_rows_used"] == 960  # the 40% replay floor caps the new rows


def test_the_driver_constants_the_protocol_relies_on():
    source = (REPO / "scripts/edgethink/h3_qat_23.py").read_text(encoding="utf-8")
    start = PROTOCOL["start"]
    assert f'AFFINE_PARAMS_SHA256 = "{start["fixed_affine_w3_grid_sha256"]}"' in source
    assert f'STEP0_FAKE_QUANT_SHA256 = "{start["grid_calibration_reference_digest"]}"' in source
    assert start["expected_step0_fake_quant_digest"] != start["grid_calibration_reference_digest"]
    # Wave D's driver starts from the pre-Wave-D master, so Wave G cannot reuse it unchanged.
    assert start["decoder_master_sha256"] not in source


def test_wave_d_exposure_matches_its_trainer_records():
    seen = []
    for stage in (1, 2):
        path = _need(REPO / f"artifacts/h3_qat_23/train/trainer_metrics_stage{stage}.json")
        logs = [entry for entry in json.loads(path.read_text(encoding="utf-8"))["logs"] if "loss" in entry]
        seen.append(logs[-1]["num_unmasked_output_tokens_seen"])
    measured = PROTOCOL["exposure"]["wave_d_measured"]
    assert sum(seen) == measured["supervised_tokens"]
    assert round(sum(seen) / 250, 1) == measured["per_step"]


def test_baseline_is_the_seed0_score_file():
    path = _need(REPO / "logs/23d/scores/h3_qat_ple_int4_seed0.json")
    seed = json.loads(path.read_text(encoding="utf-8"))["candidate"]["seeds"][0]
    base = PROTOCOL["baseline"]
    pairs = {"strict_math": "dev_math", "relaxed_math": "dev_math_relaxed", "ifeval": "ifeval",
             "mmlu_pro_non_math": "mmlu", "bfcl": "bfcl", "boxed_valid": "dev_math_boxed_valid",
             "truncated": "dev_math_truncated", "tokens_per_relaxed_correct": "tokens_per_correct_relaxed"}  # fmt: skip
    for ours, theirs in pairs.items():
        assert base[ours] == pytest.approx(seed[theirs]), ours


def test_quantitative_subset_counts():
    path = _need(REPO / "artifacts/deploy_22f/h3_qat_ple_int4_seed0/reports.json")
    items = json.loads(path.read_text(encoding="utf-8"))["mmlu_pro_non_math"]["items"]
    subset = PROTOCOL["baseline"]["mmlu_pro_quantitative"]
    chosen = [item for item in items if item["subject"] in subset["subjects"]]
    assert (len(chosen), sum(item["correct"] for item in chosen)) == (subset["items"], subset["correct"])


def test_thresholds_are_the_stated_item_counts():
    counts = PROTOCOL["baseline"]["counts"]
    assert round(100 * 89 / counts["math"], 2) == 59.33 and round(100 * 156 / counts["mmlu_pro_non_math"], 2) == 65.0
    assert round(100 * 80 / counts["math"], 2) == 53.33 and round(100 * 126 / counts["ifeval"], 2) == 78.75
    assert round(100 * 137 / counts["bfcl"], 3) == 85.625 and round(100 * 83 / counts["math"], 2) == 55.33
    assert "59.33" in PROTOCOL["screening"]["pass_if_any"]["relaxed_math"]
    assert "5,850" in PROTOCOL["screening"]["pass_if_any"]["efficiency"]


def test_memory_accounting_matches_the_vllm_logs():
    accounting = PROTOCOL["memory_accounting"]
    checked = 0
    for entry in accounting["measured"]:
        for log in entry["logs"]:
            path = REPO / log
            if not path.exists():
                continue
            starts = wg.parse_vllm_log(path.read_text(encoding="utf-8", errors="replace"))
            assert starts, log
            for start in starts:
                assert start["max_num_batched_tokens"] == entry["max_num_batched_tokens"], log
                assert start["model_loading_gib"] == entry["model_loading_gib"], log
                assert start["args"]["max_model_len"] == entry["max_model_len"], log
                assert start["args"]["gpu_memory_utilization"] == pytest.approx(entry["gpu_memory_utilization"])
                assert ("max_num_batched_tokens" in start["args"]) == (entry["max_num_batched_tokens_set_by"] == "passed")
            checked += 1
    if not checked:
        pytest.skip("no vLLM log is present here")
    by_mnbt = {e["max_num_batched_tokens"]: e["model_loading_gib"] for e in accounting["measured"]}
    assert by_mnbt == {16384: 5.97, 8192: 5.81, 4096: 5.73}


def test_the_base_weight_figure_is_an_extrapolation_from_the_measured_points():
    extrapolated = PROTOCOL["memory_accounting"]["extrapolated"]
    assert "EXTRAPOLATION" in extrapolated["status"]
    per_token = 42 * 256 * 2
    implied = [gib - mnbt * per_token / 2**30 for mnbt, gib in ((4096, 5.73), (8192, 5.81), (16384, 5.97))]
    low, high = extrapolated["range_gib"]
    assert all(low - 0.001 <= value <= high + 0.001 for value in implied)
    assert low <= extrapolated["mnbt_independent_part_gib"] <= high
    assert all(entry["model_loading_gib"] != extrapolated["mnbt_independent_part_gib"]
               for entry in PROTOCOL["memory_accounting"]["measured"])  # fmt: skip


def test_costs_add_up():
    items = PROTOCOL["costs"]["items"]
    assert items["g1_training_200_steps"]["dollars"] == wg.training_dollars(200)
    assert items["g1_training_200_steps"]["at_150_steps"] == wg.training_dollars(150)
    assert items["incumbent_validation_seeds_0_2"]["dollars"] == wg.rtx_dollars(3 * 240 + 400)
    assert abs(wg.h200_dollars_per_hour() - PROTOCOL["costs"]["basis"]["hf_h200_dollars_per_hour"]) < 0.001
    confirm = ("g1_confirm_seeds_1_2_with_validation", "g0_confirm_seeds_1_2_with_validation",
               "h3_affine_4_reference_seeds_1_2")  # fmt: skip
    confirmation = round(sum(items[key]["dollars"] for key in confirm), 2)
    assert confirmation == PROTOCOL["costs"]["subtotals"]["confirmation"]
    assert round(PROTOCOL["costs"]["subtotals"]["through_screen"] + confirmation, 2) == PROTOCOL["costs"]["total_dollars"]


def test_solver_spec_tool_format_is_the_templates():
    template = (REPO / "configs/edgethink/gemma4_edgethink_train.jinja").read_text(encoding="utf-8")
    for token in ("<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>"):
        assert token in template
        assert token in SOLVER["native_tool_call_format"]["special_token_ids"]
    assert "declaration:" in template and "call:" in template and "response:" in template
    assert "<channel|>" in template


def test_special_token_ids_against_the_pinned_tokenizer():
    hub = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E4B-it/snapshots"
    files = sorted(hub.glob("*/tokenizer.json")) if hub.exists() else []
    if not files:
        pytest.skip("the pinned tokenizer is not cached here")
    added = {t["content"]: t["id"] for t in json.loads(files[0].read_text(encoding="utf-8"))["added_tokens"]}
    for token, token_id in SOLVER["native_tool_call_format"]["special_token_ids"].items():
        assert added[token] == token_id
    assert re.search(r"\(id 101\)", PROTOCOL["forced_thinking_budget"]["findings"]["gemma4_close"])
    assert added["<channel|>"] == 101
