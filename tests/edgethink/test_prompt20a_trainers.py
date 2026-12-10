"""Prompt 20a: the SFT and SMPO launchers, their smoke recipes, the smoke driver's checks, and the SMPO loss at
``chosen_sft_ratio: 1.0`` read from Halo's own source.

Halo does not import here: its loss is extracted from source by AST (or, for a module that imports nothing of
Halo, executed from its file), and its scripts are replaced by stand-ins that call the patched names in Halo's order.
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import importlib.util
import json
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformers
import yaml

REPO = Path(__file__).resolve().parents[2]
HALO = REPO / "halo"
RECIPES = REPO / "configs" / "edgethink" / "recipes"
sys.path.insert(0, str(REPO / "scripts" / "edgethink"))
sys.path.insert(0, str(REPO))

import gate12_probe as probe  # noqa: E402
import launcher_common as common  # noqa: E402
import sft_smpo_smoke as smoke  # noqa: E402
import train_sft  # noqa: E402
import train_smpo  # noqa: E402
from quantization import STEQuantizedLinear  # noqa: E402

SFT_RECIPE = RECIPES / "sft_b1_step600_smoke.yaml"
SMPO_RECIPE = RECIPES / "smpo_b1_step600_smoke.yaml"
B1_RECIPE = RECIPES / "grpo_path_b_b1_step600.yaml"
TOY_QUANTIZER = {**common.QUANTIZER, "expected_wrapped_linears": 24}
# Keys of the recipes that TRL's ModelConfig and SFTConfig own (TRL is not installed here; the in-image preflight
# parses the whole recipe with Halo's own parser).
TRL_OWNED_KEYS = {"model_name_or_path", "attn_implementation", "max_length", "packing", "padding_free"}


def _source(relative: str) -> str:
    return (HALO / relative).read_text(encoding="utf-8")


# --- recipes and launchers ---------------------------------------------------------------------------------------


def _declared_fields(*relatives: str) -> set[str]:
    """Field names the dataclasses of Halo's config modules declare, read from source."""
    names = set()
    for relative in relatives:
        for node in ast.walk(ast.parse(_source(relative))):
            if isinstance(node, ast.ClassDef):
                names |= {item.target.id for item in node.body if isinstance(item, ast.AnnAssign)}
    return names


def _known_keys(*relatives: str) -> set[str]:
    hf = {field.name for field in dataclasses.fields(transformers.TrainingArguments)}
    common_modules = ("configs/script_arguments.py", "configs/parallelism_arguments.py")
    return _declared_fields(*common_modules, *relatives) | hf | TRL_OWNED_KEYS


def test_the_smoke_recipes_use_only_declared_keys_and_bind_the_b1_start():
    b1_halo, b1_edge = common.load_recipe(B1_RECIPE)
    for recipe, owner in ((SFT_RECIPE, "configs/sft.py"), (SMPO_RECIPE, "configs/preference.py")):
        halo, edge = common.load_recipe(recipe)
        assert sorted(set(halo) - _known_keys(owner)) == [], recipe.name
        for key in common.START_KEYS:
            assert edge[key] == b1_edge[key]
        assert halo["model_name_or_path"] == b1_halo["model_name_or_path"] == edge["start_checkpoint"]
        assert halo["output_dir"].startswith("/tmp/edgethink_20a_smoke/")
        assert (halo["max_steps"], halo["save_steps"], halo["per_device_train_batch_size"]) == (2, 2, 1)
        assert halo["gradient_accumulation_steps"] == 1 and halo["save_strategy"] == "steps"
    sft, _ = common.load_recipe(SFT_RECIPE)
    assert sft["max_length"] == 8192 and sft["gradient_checkpointing"] is True and sft["learning_rate"] <= 1e-6
    smpo, _ = common.load_recipe(SMPO_RECIPE)
    assert smpo["chosen_sft_ratio"] == 1.0
    assert (smpo["max_length"], smpo["max_prompt_length"], smpo["max_completion_length"]) == (9216, 1024, 8192)


def test_the_launcher_plans_name_halos_scripts_and_the_names_they_patch():
    sft_plan = train_sft.validate_sft_recipe(*common.load_recipe(SFT_RECIPE))
    smpo_plan = train_smpo.validate_smpo_recipe(*common.load_recipe(SMPO_RECIPE))
    assert sft_plan["halo_script"] == "scripts/training/sft.py"
    assert smpo_plan["halo_script"] == "scripts/training/preference/smpo.py"
    for plan in (sft_plan, smpo_plan):
        assert plan["exploratory"] == "pilot_b1_w4_attn_down_act" and plan["quantizer"] == common.QUANTIZER
        assert plan["runtime_patches"][0] == common.PER_TOWER_ATTENTION_PATCH
        assert "the start snap check" in plan["runtime_patches"][1]
        # run_patched_script raises on a name the script lacks; both scripts import these at module level.
        tree = ast.parse((REPO / plan["halo_script"]).read_text(encoding="utf-8"))
        imported = {alias.name for node in tree.body if isinstance(node, ast.ImportFrom) for alias in node.names}
        assert {"load_policy_model", "run_trainer", "with_distributed_teardown"} <= imported
    assert smpo_plan["loss"] == {"chosen_sft_ratio": 1.0, "loss_type": "smooth_lower_bound"}


@pytest.mark.parametrize(
    ("validate", "recipe", "key", "value", "message"),
    [
        (train_sft.validate_sft_recipe, SFT_RECIPE, "packing", True, "packing is True, required False"),
        (train_sft.validate_sft_recipe, SFT_RECIPE, "use_liger_kernel", True, "use_liger_kernel is True"),
        (train_sft.validate_sft_recipe, SFT_RECIPE, "assistant_message_template", "<start>", "assistant_message"),
        (train_sft.validate_sft_recipe, SFT_RECIPE, "save_only_model", True, "save_only_model is True"),
        (train_smpo.validate_smpo_recipe, SMPO_RECIPE, "padding_free", True, "padding_free is True"),
        (train_smpo.validate_smpo_recipe, SMPO_RECIPE, "attn_implementation", "eager", "attn_implementation"),
        (train_smpo.validate_smpo_recipe, SMPO_RECIPE, "model_name_or_path", "google/gemma-4-E4B-it", "start_check"),
    ],
)
def test_a_recipe_off_the_launcher_settings_is_refused(validate, recipe, key, value, message):
    halo, edge = common.load_recipe(recipe)
    halo[key] = value
    with pytest.raises(common.RecipeError, match=message):
        validate(halo, edge)


def test_a_recipe_with_part_of_the_start_keys_or_the_wrong_stage_is_refused():
    halo, edge = common.load_recipe(SFT_RECIPE)
    with pytest.raises(common.RecipeError, match="needs all of"):
        train_sft.validate_sft_recipe(halo, {**edge, "start_snap_sha256": None})
    with pytest.raises(common.RecipeError, match="runs stage 'smpo'"):
        train_smpo.validate_smpo_recipe(halo, edge)


def _teardown(main):
    return main


def test_the_sft_launcher_wraps_what_halo_loads_and_runs_the_observers_around_the_staged_runner(tmp_path):
    log: dict = {"order": []}
    module = types.ModuleType("fake_sft_script")
    policy_load = collections.namedtuple("PolicyLoad", ["model", "processing_class", "tokenizer", "is_vlm"])
    module.load_policy_model = lambda *a, **k: policy_load(probe.build_toy_probe_model(0).model, "proc", "tok", False)
    module.with_distributed_teardown = _teardown
    halo_run_trainer = module.run_trainer = lambda trainer, context, **k: log["order"].append("halo run_trainer")
    output_dir = tmp_path / "sft"

    def main():
        policy = module.load_policy_model("context", "config")
        log["student"], log["argv"] = policy.model, list(sys.argv)
        trainer = types.SimpleNamespace(
            add_callback=lambda callback: log.setdefault("callbacks", []).append(type(callback).__name__),
            state=types.SimpleNamespace(global_step=0),
            args=types.SimpleNamespace(output_dir=str(output_dir), save_strategy="steps", save_steps=2),
        )
        module.run_trainer(trainer, "context", method_name="SFT")

    module.main = main

    def observer(trainer, state):
        log["order"].append("observe")
        return lambda: log["order"].append("finish")

    halo, _ = common.load_recipe(SFT_RECIPE)
    plan = {"stage": "sft", "halo_script": train_sft.SFT_SCRIPT, "quantizer": TOY_QUANTIZER,
            "output_dir": str(output_dir)}  # fmt: skip
    state = train_sft.run_halo_script(
        {**halo, "model_name_or_path": str(tmp_path / "base")}, plan, ["--seed=1"], module=module,
        enable_attn=lambda: {"changed": True}, stop_at_step=2, observers=[observer],
    )  # fmt: skip
    assert log["order"] == ["observe", "halo run_trainer", "finish"]
    assert "StopAtStep" in log["callbacks"] and "Guard" in log["callbacks"]       # the staged runner is in the chain
    assert module.run_trainer is halo_run_trainer                                    # and restored afterwards
    assert len([m for m in log["student"].modules() if isinstance(m, STEQuantizedLinear)]) == 24
    assert state["manifest"]["wrap"]["num_wrapped_modules"] == 24 and log["argv"][2:] == ["--seed=1"]
    passed = yaml.safe_load(Path(log["argv"][1]).read_text(encoding="utf-8"))
    assert passed["train_on_completions_only"] is True and passed["assistant_message_template"] == "<|turn>model\n"
    assert Path(passed["chat_template"]).is_file() and b"\r" not in Path(passed["chat_template"]).read_bytes()
    sidecar = json.loads((output_dir / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))
    assert sidecar["stage"] == "sft"


# --- Halo's SMPO loss at chosen_sft_ratio 1.0 --------------------------------------------------------------------


def _smpo_objective_namespace() -> dict:
    """``MARGIN_LOSSES``, ``cp_global_mean``, ``cp_quantile`` and ``SMPOObjective`` of Halo's source; the CP sum is
    never reached without a CP group."""
    relative = "trainers/preference/smpo_objective.py"
    wanted = {"MARGIN_LOSSES", "cp_global_mean", "cp_quantile", "SMPOObjective"}
    nodes = [
        node for node in ast.parse(_source(relative)).body
        if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted)
        or (isinstance(node, (ast.Assign, ast.AnnAssign)) and getattr(getattr(node, "target", None), "id", None)
            in wanted)
    ]  # fmt: skip
    namespace = {"torch": torch, "F": F, "dist": dist, "dataclass": dataclass, "fields": fields,
                 "Callable": Callable, "cp_sum_rows": None}  # fmt: skip
    exec(compile(ast.Module(body=nodes, type_ignores=[]), relative, "exec"), namespace)  # noqa: S102
    assert wanted <= set(namespace)
    return namespace


def _halo_module_from_file(relative: str):
    """A Halo module that imports nothing of Halo, executed from its file."""
    spec = importlib.util.spec_from_file_location(f"halo_{Path(relative).stem}_under_test", HALO / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _total_loss_expression() -> ast.expr:
    """The right-hand side of ``total_loss = ...`` in ``SMPOTrainer.get_batch_loss_metrics``."""
    tree = ast.parse(_source("trainers/preference/smpo.py"))
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "get_batch_loss_metrics")
    assign = next(
        n for n in ast.walk(method)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "total_loss"
    )  # fmt: skip
    return assign.value


def test_halos_smpo_total_loss_is_the_margin_plus_the_ratio_weighted_sft_terms():
    expected = ast.parse(
        "split_rows_mean(margin_losses, kept_pairs) + (ratio * chosen_sft_loss + (1 - ratio) * rejected_sft_loss)",
        mode="eval",
    ).body
    assert ast.dump(_total_loss_expression()) == ast.dump(expected)
    source = _source("trainers/preference/smpo.py")
    # The SFT term reads the pre-clip NLL; the margin reads the clipped, length-normalized sequence log-probs.
    assert "per_token_nll = -per_token_logps\n" in source
    assert "seq_logps = cp_global_mean(per_token_logps.sum(dim=-1), loss_mask.sum(dim=-1), cp_config)" in source
    assert source.index("per_token_nll = -per_token_logps") < source.index("self.objective.clip_log_probs(")
    margin = _smpo_objective_namespace()["MARGIN_LOSSES"]["smooth_lower_bound"]
    scaled = torch.tensor([-0.7, 0.0, 0.4])
    assert torch.equal(margin(scaled), torch.relu(-scaled).pow(2))


def _smpo_loss_parts(logits: torch.Tensor, labels: torch.Tensor, ratio: float, margin: float):
    """Halo's SMPO loss on one pair (row 0 chosen, row 1 rejected), composed as ``concatenated_forward`` and
    ``get_batch_loss_metrics`` compose it, from the functions of Halo's source."""
    namespace = _smpo_objective_namespace()
    logprobs = _halo_module_from_file("kernels/logprobs.py")
    split_rows_mean = _halo_function("trainers/loop/evaluation.py", "split_rows_mean")
    objective = namespace["SMPOObjective"](
        beta=1.2, loss_type="smooth_lower_bound", chosen_sft_ratio=ratio, lower_clip_percentile=0.02,
        upper_clip_percentile=None, min_log_prob=-2.3,
    )  # Halo's defaults beside the ratio
    per_token_logps, loss_mask = logprobs.next_token_logprobs(logits, labels, 0)
    per_token_logps = per_token_logps.masked_fill(~loss_mask, 0)
    per_token_nll = -per_token_logps
    is_chosen = torch.arange(2) < 1
    clipped = objective.clip_log_probs(per_token_logps, loss_mask, is_chosen.unsqueeze(1), None)
    seq_logps = namespace["cp_global_mean"](clipped.sum(dim=-1), loss_mask.sum(dim=-1), None)
    margin_losses, _, _ = objective.margin_loss(seq_logps[:1], seq_logps[1:], margin)
    parts = {
        "margin_losses": margin_losses,
        "kept_pairs": 1,
        "ratio": objective.chosen_sft_ratio,
        "chosen_sft_loss": namespace["cp_global_mean"](per_token_nll[:1].sum(), loss_mask[:1].sum(), None),
        "rejected_sft_loss": namespace["cp_global_mean"](per_token_nll[1:].sum(), loss_mask[1:].sum(), None),
        "split_rows_mean": split_rows_mean,
    }
    total = eval(compile(ast.Expression(_total_loss_expression()), "smpo.py", "eval"), parts)  # noqa: S307
    return total, parts, seq_logps


def _halo_function(relative: str, name: str):
    tree = ast.parse(_source(relative))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace: dict = {"torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), relative, "exec"), namespace)  # noqa: S102
    return namespace[name]


def _pair(chosen_peak: float, rejected_peak: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits ``[2, 6, 7]`` with each completion target raised by its row's peak; two prompt positions ignored."""
    targets = torch.tensor([[1, 2, 3, 4, 5, 6], [1, 2, 6, 5, 4, 3]])
    labels = targets.clone()
    labels[:, :2] = smoke.IGNORE_INDEX
    logits = torch.zeros(2, 6, 7, dtype=torch.float64)
    for row, peak in ((0, chosen_peak), (1, rejected_peak)):
        for position in range(5):
            logits[row, position, targets[row, position + 1]] = peak
    return logits.requires_grad_(True), labels


def test_at_ratio_one_the_rejected_nll_adds_exactly_zero_gradient_and_the_margin_moves_the_rejected_side():
    logits, labels = _pair(chosen_peak=1.0, rejected_peak=1.0)
    total, parts, seq_logps = _smpo_loss_parts(logits, labels, ratio=1.0, margin=0.35)
    assert float(parts["ratio"]) == 1.0
    rejected_nll_term = (1 - parts["ratio"]) * parts["rejected_sft_loss"]
    (rejected_term,) = torch.autograd.grad(rejected_nll_term, logits, retain_graph=True)
    assert torch.equal(rejected_term, torch.zeros_like(logits))                    # exactly 0.0, every element
    assert float(parts["rejected_sft_loss"]) > 0                                   # the term itself is not zero
    # Equal sides: chosen - rejected = 0 < the margin, so the margin loss is active.
    assert float(parts["margin_losses"]) > 0
    margin_term = parts["split_rows_mean"](parts["margin_losses"], 1)
    (margin_grad,) = torch.autograd.grad(margin_term, logits, retain_graph=True)
    assert margin_grad[1].abs().sum() > 0                                          # the rejected row moves
    (total_grad,) = torch.autograd.grad(total, logits)
    assert torch.allclose(total_grad[1], margin_grad[1], rtol=0, atol=1e-15)       # and through the margin alone
    # Halo's floor and lower-percentile clip stop the gradient of the clipped rejected tokens only.
    moved = (margin_grad[1].abs().sum(dim=-1) > 0)[2:5]
    assert int(moved.sum()) >= 2


def test_at_ratio_one_an_inactive_margin_leaves_the_rejected_side_with_exactly_zero_gradient():
    logits, labels = _pair(chosen_peak=6.0, rejected_peak=1.0)
    total, parts, seq_logps = _smpo_loss_parts(logits, labels, ratio=1.0, margin=0.35)
    assert float(seq_logps[0] - seq_logps[1]) > 0.35 and float(parts["margin_losses"]) == 0.0
    (total_grad,) = torch.autograd.grad(total, logits)
    assert torch.equal(total_grad[1], torch.zeros_like(total_grad[1]))
    assert total_grad[0].abs().sum() > 0                                           # the chosen SFT term trains


def test_below_ratio_one_the_rejected_nll_does_reach_the_gradient():
    logits, labels = _pair(chosen_peak=6.0, rejected_peak=1.0)
    total, _, _ = _smpo_loss_parts(logits, labels, ratio=0.8, margin=0.35)
    (total_grad,) = torch.autograd.grad(total, logits)
    assert total_grad[1].abs().sum() > 0


# --- the smoke driver's checks ------------------------------------------------------------------------------------

HEADER, TURN_END_ID, NEWLINE = [7, 8, 9], 5, 10


def _blank(token_id: int) -> bool:
    return token_id == NEWLINE


def test_span_findings_accept_a_turn_right_after_the_header_and_name_each_kind_of_problem():
    ids = [2, 3, *HEADER, 11, 12, TURN_END_ID, NEWLINE, 4]
    labels = [-100, -100, -100, -100, -100, 11, 12, TURN_END_ID, NEWLINE, -100]
    good = smoke.span_findings(ids, labels, HEADER, {TURN_END_ID}, _blank)
    assert good["spans"] == [(5, 9)] and good["turn_ends"] == [8] and good["trailing_blank_tokens"] == [1]
    assert good["problems"] == [] and good["supervised_tokens"] == 4
    late = [-100] * 6 + [12, TURN_END_ID, NEWLINE, -100]                           # off by one: header + 1
    assert "does not start right after" in smoke.span_findings(ids, late, HEADER, {TURN_END_ID}, _blank)["problems"][0]
    early = [-100] * 4 + [9, 11, 12, TURN_END_ID, -100, -100]                      # the header's last token trained
    assert smoke.span_findings(ids, early, HEADER, {TURN_END_ID}, _blank)["problems"]
    unclosed = [-100] * 5 + [11, 12, -100, -100, -100]
    assert "terminator" in smoke.span_findings(ids, unclosed, HEADER, {TURN_END_ID}, _blank)["problems"][0]
    wrong = [-100] * 5 + [11, 99, TURN_END_ID, -100, -100]
    assert "differs" in smoke.span_findings(ids, wrong, HEADER, {TURN_END_ID}, _blank)["problems"][0]
    assert smoke.supervised_spans([-100, 1, 2, -100, 3]) == [(1, 3), (4, 5)]


def test_the_expected_turn_text_keeps_the_thought_as_sampled_and_trims_only_the_answer():
    message = {"role": "assistant", "content": "  \\boxed{4}\n", "reasoning_content": "2+2\n"}
    assert smoke.expected_turn_text(message, True) == "<|channel>thought\n2+2\n<channel|>\\boxed{4}<turn|>"
    assert smoke.expected_turn_text({"role": "assistant", "content": "Hi."}, False) == "Hi.<turn|>"
    no_think = json.dumps([{"role": "system", "content": smoke.NO_THINK_SENTINEL}, {"role": "user", "content": "q"}])
    assert smoke.is_thinking_off(no_think)
    assert not smoke.is_thinking_off(json.dumps([{"role": "user", "content": "q"}]))


def test_row_counts_split_supervised_tokens_by_category_and_thinking():
    counts = smoke._empty_counts()
    off = json.dumps([{"role": "system", "content": smoke.NO_THINK_SENTINEL}])
    smoke.add_row_counts(counts, {"category": "math", "messages": "[]"}, 900, {"supervised_tokens": 700,
                                                                               "problems": []})  # fmt: skip
    smoke.add_row_counts(counts, {"id": "g", "category": "general_qa", "messages": off}, 300,
                         {"supervised_tokens": 0, "problems": ["span 1-2 does not end on a terminator"]})
    assert counts["supervised_tokens"] == 700 and counts["supervised_tokens_by_category"] == {"math": 700, "other": 0}
    assert counts["supervised_tokens_by_thinking"] == {"on": 700, "off": 0}
    assert counts["rows_by_thinking"] == {"on": 1, "off": 1} and counts["rows_zero_supervised"] == 1
    assert counts["rows_with_structural_problems"] == 1 and counts["max_row_tokens"] == 900
    assert counts["problem_examples"][0]["id"] == "g"


def test_the_softcap_reference_tells_capped_once_from_uncapped_and_capped_twice():
    generator = torch.Generator().manual_seed(0)
    raw = (torch.randn(1, 9, 50, generator=generator) * 40).to(torch.bfloat16)
    labels = torch.randint(0, 50, (1, 9), generator=generator)
    labels[0, :3] = smoke.IGNORE_INDEX
    capped = (torch.tanh(raw / 30.0) * 30.0).float()                              # the model's own head
    trainer_loss = float(F.cross_entropy(capped[0, :-1], labels[0, 1:], ignore_index=smoke.IGNORE_INDEX))
    reference = smoke.softcap_cross_entropy(raw, labels, 30.0, chunk_rows=2)
    assert reference["tokens"] == 6
    verdict = smoke.softcap_verdict(reference, trainer_loss, reference["tokens"])
    assert verdict["passed"] and verdict["forms_separable"]
    assert verdict["mismatch"]["capped_once_native_dtype"] < 1e-5
    uncapped_loss = float(F.cross_entropy(raw.float()[0, :-1], labels[0, 1:], ignore_index=smoke.IGNORE_INDEX))
    assert not smoke.softcap_verdict(reference, uncapped_loss, reference["tokens"])["passed"]
    assert not smoke.softcap_verdict(reference, reference["sums"]["capped_twice"] / 6, 6)["passed"]


def _record(**changes):
    counts = {"wrapped": 258, "with_gradient": 258, "finite": 258, "nonzero": 258}
    gradients = [{"step": step, **counts} for step in (1, 2)]
    record = {
        "error": None, "wrapped": 258, "start_snap_check": "equal to the start checkpoint's snap",
        "stopped_at_step": 2, "final_checkpoint": "/tmp/x/checkpoint-2", "live_snap_sha256": "a" * 64,
        "smoke": {"error": None, "manifest_wrapped": 258, "global_step": 2, "gradients": gradients,
                  "steps": [{"seconds": 9.0, "peak_reserved": 60 * 10**9}] * 2,
                  "logs": [{"step": 1, "loss": 0.7}, {"step": 2, "loss": 0.6}]},
        "batches": [{"input_tokens": 8116, "softcap": {"passed": True}},
                    {"input_tokens": 990, "softcap": {"passed": True}}],
    }  # fmt: skip
    record.update(changes)
    return record


def test_training_gates_pass_a_clean_run_and_fail_each_broken_condition():
    assert smoke.training_gates(_record(), "sft")["passed"]
    broken = _record()
    broken["smoke"]["gradients"][1]["nonzero"] = 257
    assert not smoke.training_gates(broken, "sft")["gates"]["finite_nonzero_gradients_258"]
    nan = _record()
    nan["smoke"]["logs"][1]["loss"] = float("nan")
    assert not smoke.training_gates(nan, "sft")["gates"]["finite_loss"]
    big = _record()
    big["smoke"]["steps"] = [{"seconds": 9.0, "peak_reserved": 131 * 10**9}]
    assert not smoke.training_gates(big, "sft")["gates"]["peak_vram_below_limit"]
    short = _record(batches=[{"input_tokens": 990, "softcap": {"passed": True}}] * 2)
    assert not smoke.training_gates(short, "sft")["gates"]["near_8k_row_trained"]
    assert not smoke.training_gates(_record(batches=[{"input_tokens": 8116, "softcap": {"passed": False}}]),
                                    "sft")["gates"]["softcap_parity"]  # fmt: skip
    pairs = _record(batches=[{"shapes": {"prompt_input_ids": [1, 90], "rejected_input_ids": [1, 8082]}}])
    assert smoke.training_gates(pairs, "smpo")["gates"]["near_8k_pair_trained"]
    assert not smoke.training_gates(_record(error="Traceback ... OutOfMemoryError"), "smpo")["passed"]


def test_parity_gates_compare_the_live_reloaded_and_stored_snaps():
    parity = {"error": None, "stored_snap_sha256": "a" * 64,
              "export": {"passed": True, "exactly_on_grid": 258, "snapped_decoder_linear_sha256": "a" * 64}}
    assert smoke.parity_gates(_record(), parity)["passed"]
    assert not smoke.parity_gates(_record(live_snap_sha256="b" * 64), parity)["passed"]
    assert not smoke.parity_gates(_record(), {**parity, "stored_snap_sha256": "c" * 64})["passed"]
    unavailable = smoke.parity_gates(_record(live_snap_sha256=None, live_snap_error="DTensor"), parity)
    assert unavailable["passed"] and unavailable["live_snap_error"] == "DTensor"


def test_the_bundle_is_split_into_what_each_halo_loader_reads(tmp_path):
    message = {"role": "assistant", "content": "4", "reasoning_content": "2+2"}
    rows = [
        {"kind": "sft", "tag": "short_math", "id": "a", "messages": "[]", "tools": None, "category": "math"},
        {"kind": "sft", "tag": "near_8k_math", "id": "b", "messages": "[]", "tools": None, "category": "math",
         "source": "s"},
        {"kind": "sft", "tag": "no_think_general", "id": "c", "messages": "[]", "tools": None, "category": "x"},
        {"kind": "smpo", "tag": "short", "id": "p", "prompt": [{"role": "user", "content": "q"}],
         "chosen": [message], "rejected": [message]},
        {"kind": "smpo", "tag": "near_8k", "id": "q", "prompt": [{"role": "user", "content": "q"}],
         "chosen": [message], "rejected": [message]},
    ]  # fmt: skip
    data = tmp_path / "bundle.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    bundle = smoke.read_bundle(data)
    sft = smoke.write_training_data(bundle, "sft", tmp_path)
    written = [json.loads(line) for line in sft.read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in written] == ["b", "c"] and set(written[0]) == set(smoke.HALO_SFT_COLUMNS)
    pairs = [json.loads(line) for line in smoke.write_training_data(bundle, "smpo", tmp_path).read_text().splitlines()]
    assert len(pairs) == 2 and set(pairs[0]) == {"prompt", "chosen", "rejected"}
    data.write_text("".join(json.dumps(row) + "\n" for row in rows[:3]), encoding="utf-8")
    with pytest.raises(ValueError, match="lacks the rows tagged"):
        smoke.read_bundle(data)


def test_a_completion_without_a_closed_thought_or_an_answer_is_not_a_smoke_row():
    assert smoke._finished_message("<|channel>thought\nwork<channel|>The answer is 4.<turn|>") == {
        "role": "assistant", "content": "The answer is 4.", "reasoning_content": "work"
    }
    assert smoke._finished_message("<|channel>thought\nstill thinking") is None
    assert smoke._finished_message("<|channel>thought\nwork<channel|>  ") is None
