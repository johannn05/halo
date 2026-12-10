"""CPU tests for the training launchers: recipe validation, arm parity, reward wiring, the Path B advantage patch,
the readiness gate, and the runtime patches run against stand-ins for Halo's training scripts.

Halo does not import here. Each stand-in script has the names the real one has at module level and a ``main`` that
calls them in the real order, so the tests check that a patch reaches the call it is meant to replace.
"""

from __future__ import annotations

import importlib.util
import collections
import json
import pickle
import sys
import types
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from data import TeacherCacheReader, TeacherCacheWriter
from evaluation.generation import W3_GROUP_SIZE
from evaluation.parsing import THOUGHT_END, THOUGHT_START
from objectives import batch_normalized_grpo_advantages, build_completion_mask, score_teacher_chunked
from quantization import STEQuantizedLinear, fixed_clip, snap_weight

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
RECIPES = REPO_ROOT / "configs" / "edgethink" / "recipes"
sys.path.insert(0, str(SCRIPTS))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


import launcher_common as common  # noqa: E402 - the module the launchers themselves import

qad = _load("train_qad")
grpo = _load("train_grpo")
probe = _load("gate12_probe")
competition = _load("eval_competition")

TOY_QUANTIZER = {**common.QUANTIZER, "expected_wrapped_linears": 24}
REFERENCE_COLUMN = "ref_per_token_logps"


def think(answer: str) -> str:
    return f"{THOUGHT_START}reasoning{THOUGHT_END}{answer}<turn|>"


# ---------------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------------


def test_shipped_recipes_are_valid_and_the_arms_are_in_parity():
    assert sorted(path.name for path in RECIPES.glob("*.yaml")) == [
        "affine_sft_23_centered.yaml",
        "affine_sft_23_cpdi.yaml",
        "affine_sft_23_orig.yaml",
        "grpo_path_a_control.yaml",
        "grpo_path_a_flagship.yaml",
        "grpo_path_b_b1_step600.yaml",
        "grpo_path_b_b1_step600_pilot18b.yaml",
        "grpo_path_b_offline.yaml",
        "opd_w3_g32_pilot_a974.yaml",
        "qad_w3_affine_21b2.yaml",
        "qad_w3_g128.yaml",
        "qad_w3_g32_control_pilot_a974.yaml",
        "qad_w3_g64.yaml",
        "sft_b1_21a_random_correct.yaml",
        "sft_b1_21a_shortest_natural.yaml",
        "sft_b1_step600_smoke.yaml",
        "smpo_arm_b_21d.yaml",
        "smpo_b1_step600_smoke.yaml",
    ]
    for mode in qad.MODES:
        plan = qad.validate_qad_recipe(*common.load_recipe(RECIPES / "qad_w3_g64.yaml"), mode)
        assert plan["quantizer"] == common.QUANTIZER and plan["resumable"] is True and plan["mode"] == mode
        assert "exploratory" not in plan
        # The pre-registered grid stays runnable as the ablation recipe, and says what it is.
        ablation = qad.validate_qad_recipe(*common.load_recipe(RECIPES / "qad_w3_g128.yaml"), mode)
        assert ablation["quantizer"] == {**common.QUANTIZER, "group_size": 128}
        assert ablation["exploratory"].startswith("group_size 128: the pre-registered ablation grid, not the active")
    control = common.load_recipe(RECIPES / "grpo_path_a_control.yaml")
    flagship = common.load_recipe(RECIPES / "grpo_path_a_flagship.yaml")
    grpo.assert_arm_parity(control, flagship)
    arms = (("control", control), ("flagship", flagship))
    plans = {arm: grpo.validate_grpo_recipe(*recipe, arm, "a") for arm, recipe in arms}
    assert plans["control"]["shared_settings"] == plans["flagship"]["shared_settings"] == {
        "scale_rewards": "batch",
        "scale_rewards_std_floor": 0.05,
        "drop_degenerate_groups": True,
        "beta": 0.02,
        "use_chunked_grpo_logprobs": True,
        "entropy_coef": 0.0,
        "use_maxrl": False,
        "use_rlrr": False,
        "remove_unused_columns": False,
        "num_generations": 8,
        "use_vllm": True,
        "vllm_mode": "server",
    }
    assert plans["control"]["reward"] == "objectives.make_trl_correctness_only_reward_fn"
    assert plans["flagship"]["reward"] == "objectives.make_trl_efficiency_reward_fn"
    differing = {key for key in control[0] if control[0][key] != flagship[0].get(key)}
    assert differing == {"output_dir", "run_name"}
    offline = common.load_recipe(RECIPES / "grpo_path_b_offline.yaml")
    for arm in grpo.ARMS:
        plan = grpo.validate_grpo_recipe(*offline, arm, "b")
        assert plan["shared_settings"]["kl_beta"] == 0.02 and plan["halo_script"] == "scripts/training/grpo/offline.py"
    # The edgethink block never reaches Halo.
    halo, edge = control
    assert "edgethink" not in halo and edge["stage"] == "grpo"
    assert yaml.safe_load(common.write_halo_config(halo).read_text(encoding="utf-8")) == halo


def _online():
    halo, edge = common.load_recipe(RECIPES / "grpo_path_a_flagship.yaml")
    return dict(halo), dict(edge)


@pytest.mark.parametrize(
    "key, value",
    [
        ("scale_rewards", "group"),
        ("scale_rewards_std_floor", 0.0),
        ("drop_degenerate_groups", False),
        ("beta", 0.0),
        ("use_chunked_grpo_logprobs", False),
        ("entropy_coef", 0.01),
        ("use_maxrl", True),
        ("use_rlrr", True),
        ("remove_unused_columns", True),
        ("num_generations", 2),
        ("vllm_mode", "colocate"),
    ],
)
def test_a_recipe_that_changes_a_shared_setting_is_refused(key, value):
    halo, edge = _online()
    halo[key] = value
    with pytest.raises(common.RecipeError, match=key):
        grpo.validate_grpo_recipe(halo, edge, "flagship", "a")
    del halo[key]
    with pytest.raises(common.RecipeError, match=f"{key} is not set"):
        grpo.validate_grpo_recipe(halo, edge, "flagship", "a")


def test_grpo_recipe_refusals_and_parity_failures():
    halo, edge = _online()
    with pytest.raises(common.RecipeError, match="written for arm 'flagship'"):
        grpo.validate_grpo_recipe(halo, edge, "control", "a")
    with pytest.raises(common.RecipeError, match="written for path 'a'"):
        grpo.validate_grpo_recipe(halo, edge, "flagship", "b")
    with pytest.raises(common.RecipeError, match="frozen value is 3"):
        grpo.validate_grpo_recipe(halo, {**edge, "quantizer": {"bits": 4}}, "flagship", "a")
    with pytest.raises(common.RecipeError, match="not a quantizer setting"):
        grpo.validate_grpo_recipe(halo, {**edge, "quantizer": {"mode": "ptq"}}, "flagship", "a")
    with pytest.raises(common.RecipeError, match="use_peft"):
        grpo.validate_grpo_recipe({**halo, "use_peft": True}, edge, "flagship", "a")
    with pytest.raises(common.RecipeError, match="stage"):
        grpo.validate_grpo_recipe(halo, {**edge, "stage": "qad"}, "flagship", "a")
    # A true value of the wrong type does not pass for the required one.
    with pytest.raises(common.RecipeError, match="entropy_coef"):
        grpo.validate_grpo_recipe({**halo, "entropy_coef": 0}, edge, "flagship", "a")
    try:
        grpo.validate_grpo_recipe({**halo, "beta": 0.0, "use_maxrl": True}, edge, "flagship", "a")
    except common.RecipeError as error:
        assert len(error.problems) == 2                                   # every problem is listed, not the first

    offline_halo, offline_edge = common.load_recipe(RECIPES / "grpo_path_b_offline.yaml")
    with pytest.raises(common.RecipeError, match="offline_advantage"):
        per_group = {**offline_edge, "offline_advantage": {"scale": "group"}}
        grpo.validate_grpo_recipe(offline_halo, per_group, "control", "b")
    with pytest.raises(common.RecipeError, match="kl_beta"):
        grpo.validate_grpo_recipe({**offline_halo, "kl_beta": 0.0}, offline_edge, "control", "b")
    with pytest.raises(common.RecipeError, match="best_completion_emphasis"):
        grpo.validate_grpo_recipe({**offline_halo, "best_completion_emphasis": 1.5}, offline_edge, "control", "b")
    # Halo computes the advantages inside its tokenization map, so that map stays in the launcher's process.
    assert offline_halo["dataset_num_proc"] == 1
    for workers in (None, 4):
        with pytest.raises(common.RecipeError, match="dataset_num_proc"):
            grpo.validate_grpo_recipe({**offline_halo, "dataset_num_proc": workers}, offline_edge, "control", "b")

    control = common.load_recipe(RECIPES / "grpo_path_a_control.yaml")
    with pytest.raises(common.RecipeError, match="learning_rate"):
        grpo.assert_arm_parity(control, ({**halo, "learning_rate": 2.0e-06}, edge))
    with pytest.raises(common.RecipeError, match="num_generations"):
        grpo.assert_arm_parity(control, ({**halo, "num_generations": 16}, edge))
    with pytest.raises(common.RecipeError, match="max_grad_norm"):
        grpo.assert_arm_parity(control, ({**halo, "max_grad_norm": 1.0}, edge))          # a key only one arm sets
    with pytest.raises(common.RecipeError, match="one control and one flagship"):
        grpo.assert_arm_parity((halo, edge), (halo, edge))
    with pytest.raises(common.RecipeError, match="edgethink.quantizer"):
        grpo.assert_arm_parity(control, (halo, {**edge, "quantizer": {"bits": 3}}))
    grpo.assert_arm_parity(control, ({**halo, "output_dir": "elsewhere", "run_name": "other"}, edge))


def test_qad_recipe_refusals():
    halo, edge = common.load_recipe(RECIPES / "qad_w3_g64.yaml")
    for key, value, reason in (
        ("distill_loss", "reverse_kl", "distill_loss"),
        ("distill_topk", 16, "distill_topk"),
        ("use_chunked_distillation_loss", False, "use_chunked_distillation_loss"),
        ("save_only_model", True, "save_only_model"),
        ("use_peft", True, "use_peft"),
        ("lowp_precision", "fp8", "lowp_precision"),
        ("save_strategy", "no", "resumable"),
        ("teacher_model", "", "teacher_model"),
    ):
        with pytest.raises(common.RecipeError, match=reason):
            qad.validate_qad_recipe({**halo, key: value}, edge, "halo_trainer")
    with pytest.raises(common.RecipeError, match="group_size"):
        qad.validate_qad_recipe(halo, {**edge, "quantizer": {"group_size": 32}}, "halo_trainer")
    with pytest.raises(common.RecipeError, match="cached_teacher.cache_dir"):
        qad.validate_qad_recipe(halo, {**edge, "cached_teacher": {"steps": 10}}, "cached_teacher")
    with pytest.raises(common.RecipeError, match="mode"):
        qad.validate_qad_recipe(halo, edge, "ptq")
    # The cached mode does not need the Halo-trainer keys.
    assert qad.validate_qad_recipe({**halo, "distill_topk": 16}, edge, "cached_teacher")["halo_script"] is None


def test_dry_run_config_commands(tmp_path, capsys):
    for name in ("qad_w3_g64.yaml", "qad_w3_g128.yaml"):
        assert qad.main([str(RECIPES / name), "--dry-run-config"]) == 0
        assert qad.main([str(RECIPES / name), "--dry-run-config", "--mode", "cached_teacher"]) == 0
    flagship, control = RECIPES / "grpo_path_a_flagship.yaml", RECIPES / "grpo_path_a_control.yaml"
    flagship_run = [str(flagship), "--arm", "flagship", "--path", "a", "--dry-run-config"]
    assert grpo.main(flagship_run + ["--check-parity", str(control)]) == 0
    offline = str(RECIPES / "grpo_path_b_offline.yaml")
    assert grpo.main([offline, "--arm", "control", "--path", "b", "--dry-run-config"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("dry run: the recipe is valid; nothing was loaded") == 6
    assert '"output_dir": "checkpoints/edgethink-grpo-b-control"' in printed       # the arm is appended on path b

    assert grpo.main([str(flagship), "--arm", "control", "--path", "a", "--dry-run-config"]) == 2
    broken = tmp_path / "broken.yaml"
    recipe = yaml.safe_load(control.read_text(encoding="utf-8"))
    recipe["beta"] = 0.0
    broken.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    assert grpo.main(flagship_run + ["--check-parity", str(broken)]) == 2
    assert grpo.main([str(broken), "--arm", "control", "--path", "a", "--dry-run-config"]) == 2
    assert "recipe problem: beta is 0.0" in capsys.readouterr().out
    # Without a passing probe-sync report Path A does not start.
    with pytest.raises(SystemExit, match="--gate2-report"):
        grpo.main([str(flagship), "--arm", "flagship", "--path", "a"])
    with pytest.raises(SystemExit, match="--rollouts"):
        grpo.main([offline, "--arm", "flagship", "--path", "b"])


# ---------------------------------------------------------------------------
# Reward wiring
# ---------------------------------------------------------------------------

CORRECT, WRONG, PAD = 7, 8, 0


class _Tokenizer:
    pad_token_id = PAD

    def __init__(self):
        self.calls: list[dict] = []

    def decode(self, ids, skip_special_tokens=True):
        self.calls.append({"ids": list(ids), "skip_special_tokens": skip_special_tokens})
        return think("\\boxed{4}" if ids[0] == CORRECT else "\\boxed{5}")


def test_reward_functions_read_ids_and_keep_special_tokens():
    tokenizer = _Tokenizer()
    control, flagship = grpo.build_reward_fn("control", tokenizer), grpo.build_reward_fn("flagship", tokenizer)
    assert (control.__name__, flagship.__name__) == ("edgethink_control_reward", "edgethink_flagship_reward")
    completion_ids = [
        [CORRECT] * 1000 + [PAD] * 5000,      # correct, inside the budget
        [CORRECT] * 3072 + [PAD] * 10,        # correct, 3,072 tokens once the padding is removed
        [CORRECT] * 6144,                     # correct, at the cap of the penalty
        [WRONG] * 100,                        # wrong
    ]
    # The trainer's own decoding dropped the channel markers; the ids are what the reward reads.
    kwargs = {"prompts": ["p"] * 4, "completions": ["text with markers stripped"] * 4, "answer": ["4"] * 4,
              "completion_ids": completion_ids}  # fmt: skip
    assert control(**kwargs) == [1.0, 1.0, 1.0, 0.0]
    assert flagship(**kwargs) == [1.0, 0.875, 0.5, 0.0]
    assert tokenizer.calls and all(call["skip_special_tokens"] is False for call in tokenizer.calls)
    assert PAD not in tokenizer.calls[0]["ids"] and len(tokenizer.calls[1]["ids"]) == 3072

    with pytest.raises(ValueError, match="arm"):
        grpo.build_reward_fn("baseline", tokenizer)
    with pytest.raises(ValueError, match="pad_token_id"):
        grpo.build_reward_fn("control", types.SimpleNamespace(pad_token_id=None, decode=lambda ids, **kw: ""))


# ---------------------------------------------------------------------------
# Path B: the advantage patch
# ---------------------------------------------------------------------------

REWARD_GROUPS = [
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],                              # all wrong
    [1.0, 0.99994, 0.99988, 0.99982],                  # all correct, lengths a few tokens over the budget
    [0.875, 1.0, 0.0, 0.5],
    [1.0, 1.0, 1.0, 0.0],
    [0.0, 0.5, 0.75, 1.0],
]


def test_path_b_advantages_equal_the_batch_normalized_reference(record_metric):
    calculator = grpo.BatchScaledGroupAdvantages.from_reward_groups(REWARD_GROUPS)
    flat = [reward for group in REWARD_GROUPS for reward in group]
    reference = batch_normalized_grpo_advantages(flat, 4, std_floor=0.05, drop_degenerate_groups=True)
    assert calculator.divisor == pytest.approx(reference["divisor"], rel=1e-6)
    assert calculator.batch_std == pytest.approx(reference["batch_std"], rel=1e-6)

    # Called as Halo's tokenizer calls it: one group at a time, with the method and the emphasis.
    ours = torch.tensor([a for group in REWARD_GROUPS for a in calculator(group, "quantile_norm", 0.0)])
    difference = (ours - reference["advantages"]).abs().max().item()
    assert difference <= 1e-7
    record_metric("path B advantage patch: max |difference| to batch_normalized_grpo_advantages", difference)

    tight = calculator(REWARD_GROUPS[2], "z_norm", 0.0)
    assert max(abs(a) for a in tight) < 1e-3                               # near-ties stay near zero
    per_group = torch.tensor(REWARD_GROUPS[2])
    z_norm = ((per_group - per_group.mean()) / per_group.std()).abs().max().item()
    assert z_norm > 1.0  # what per-group scaling would have made of it
    assert calculator(REWARD_GROUPS[1]) == [0.0, 0.0, 0.0, 0.0]
    assert sum(calculator(REWARD_GROUPS[3])) == pytest.approx(0.0, abs=1e-6)

    # A dataset whose rewards barely vary is divided by the floor, not by its own tiny spread.
    floored = grpo.BatchScaledGroupAdvantages.from_reward_groups([[1.0, 1.0, 1.0, 0.9999]] * 3)
    assert floored.batch_std < 0.05 and floored.divisor == pytest.approx(0.05 + 1e-4)

    assert pickle.loads(pickle.dumps(calculator))(REWARD_GROUPS[0]) == calculator(REWARD_GROUPS[0])
    with pytest.raises(ValueError, match="best_completion_emphasis"):
        calculator(REWARD_GROUPS[0], "z_norm", 1.5)
    with pytest.raises(ValueError, match="at least 4"):
        calculator([1.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        grpo.BatchScaledGroupAdvantages.from_reward_groups([[1.0]])
    with pytest.raises(ValueError):
        grpo.BatchScaledGroupAdvantages.from_reward_groups([[1.0, float("nan"), 0.0, 0.0]])


def _fake_group_rows():
    """The part of ``halo/trainers/grpo/offline/group_rows.py`` the patch touches: a module-level import that the
    tokenizer calls once per group."""
    module = types.ModuleType("fake_group_rows")
    module.compute_group_advantages = lambda rewards, method, emphasis: ["halo per-group"] * len(rewards)

    def tokenize(batch):
        return [module.compute_group_advantages(rewards, "quantile_norm", 0.0) for rewards in batch["rewards"]]

    module.tokenize_offline_grpo_rows = tokenize
    return module


def test_install_offline_batch_advantages_replaces_the_function_the_tokenizer_calls():
    module = _fake_group_rows()
    assert module.tokenize_offline_grpo_rows({"rewards": REWARD_GROUPS[:1]}) == [["halo per-group"] * 4]
    calculator = grpo.BatchScaledGroupAdvantages.from_reward_groups(REWARD_GROUPS)
    original = grpo.install_offline_batch_advantages(module, calculator)
    assert module.tokenize_offline_grpo_rows({"rewards": REWARD_GROUPS}) == [calculator(g) for g in REWARD_GROUPS]
    module.compute_group_advantages = original
    with pytest.raises(RuntimeError, match="does not fit this Halo"):
        grpo.install_offline_batch_advantages(types.ModuleType("renamed"), calculator)


# ---------------------------------------------------------------------------
# Rollouts and the Day-5 readiness gate
# ---------------------------------------------------------------------------


def _group(index: int, outcomes: list[tuple[bool, int]]) -> dict:
    completions = [
        {"text": think("\\boxed{4}" if correct else "\\boxed{5}"), "num_tokens": tokens, "truncated": False}
        for correct, tokens in outcomes
    ]
    return {"id": f"g{index}", "prompt": f"problem {index}", "answer": "4", "completions": completions}


def _write(path: Path, groups: list[dict]) -> Path:
    path.write_text("".join(json.dumps(group) + "\n" for group in groups), encoding="utf-8")
    return path


def test_readiness_gate_only_mode(tmp_path, capsys):
    mixed = [(True, 800), (False, 900), (True, 3000), (False, 700)]
    healthy = _write(tmp_path / "healthy.jsonl", [_group(i, mixed) for i in range(10)])
    recipe = str(RECIPES / "grpo_path_a_flagship.yaml")
    arguments = [recipe, "--arm", "flagship", "--path", "a", "--readiness-gate-only", "--rollouts"]
    assert grpo.main(arguments + [str(healthy)]) == 0
    assert "Day-5 readiness gate: PASS" in capsys.readouterr().out

    # Nine of ten groups all wrong: nothing to learn from, and the launcher says so with its exit code.
    sparse = [_group(i, [(False, 500)] * 4) for i in range(9)] + [_group(9, mixed)]
    assert grpo.main(arguments + [str(_write(tmp_path / "sparse.jsonl", sparse))]) == grpo.READINESS_FAILED_EXIT == 3
    printed = capsys.readouterr().out
    assert "FAIL" in printed and "all_wrong_group_frac" in printed

    # All-correct groups whose lengths straddle the budget carry a signal under the flagship reward only.
    all_correct = [_group(i, [(True, 1000), (True, 2500), (True, 4000), (True, 7000)]) for i in range(8)]
    flagship = grpo.readiness_from_rollouts(all_correct, "flagship")
    control = grpo.readiness_from_rollouts(all_correct, "control")
    assert flagship["diagnostics"]["nonzero_shaped_advantage_group_frac"] == 1.0
    assert control["diagnostics"]["nonzero_shaped_advantage_group_frac"] == 0.0
    assert flagship["gate"]["ready"] is True and control["gate"]["ready"] is False
    assert (flagship["num_groups"], flagship["group_size"]) == (8, 4)

    rows = grpo.build_offline_rows([_group(0, [(True, 1000), (True, 3072), (False, 100), (True, 6144)])], "flagship")
    # Halo's offline schema: the prompt as chat messages, one message list per completion, one reward each.
    assert len(rows) == 1 and rows[0]["rewards"] == [1.0, 0.875, 0.0, 0.5]
    assert rows[0]["prompt"] == [{"role": "user", "content": "problem 0\n\nPut your final answer in \\boxed{}."}]
    assert [len(completion) for completion in rows[0]["completions"]] == [1, 1, 1, 1]
    first = rows[0]["completions"][0][0]
    assert first == {"role": "assistant", "content": "\\boxed{4}", "reasoning_content": "reasoning"}
    assert rows[0]["completions"][2][0]["content"].endswith("\\boxed{5}")
    assert grpo.build_offline_rows([_group(0, mixed)], "control")[0]["rewards"] == [1.0, 0.0, 1.0, 0.0]

    for bad in ([_group(0, mixed[:3])], [_group(0, mixed), _group(1, mixed + mixed)], []):
        with pytest.raises(ValueError, match="same number of completions"):
            grpo.read_rollouts(_write(tmp_path / "bad.jsonl", bad))
    with pytest.raises(SystemExit, match="--rollouts"):
        grpo.main(arguments[:-1])


def test_readiness_gate_reads_the_rollouts_the_competition_eval_writes(tmp_path):
    out = tmp_path / "eval"
    assert competition.main(["--cpu-toy", "--fresh-count", "24", "--seeds", "0,1,2,3", "--out", str(out)]) == 0
    groups = grpo.read_rollouts(out / "rollouts.jsonl")
    assert len(groups) == 24 and all(len(group["completions"]) == 4 for group in groups)
    assert groups[0]["prompt_is_rendered"] is False and groups[0]["prompt"].endswith("\\boxed{}.")
    result = grpo.readiness_from_rollouts(groups, "flagship")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert result["diagnostics"]["accuracy"] == pytest.approx(summary["pass_at_1"])    # the two graders agree


def test_gate2_report_is_required_for_path_a(tmp_path):
    def report(**fields) -> Path:
        path = tmp_path / "probe_sync.json"
        passing = {"command": "probe-sync", "passed": True, "model": "google/gemma-4-E4B-it@4ecc2ba6"}
        path.write_text(json.dumps({**passing, **fields}))
        return path

    assert grpo.require_gate2_pass(report())["passed"] is True
    for fields in ({"passed": False}, {"command": "probe-model"}, {"model": "cpu-toy"}):
        with pytest.raises(SystemExit):
            grpo.require_gate2_pass(report(**fields))
    with pytest.raises(SystemExit, match="--gate2-report"):
        grpo.require_gate2_pass(None)


# ---------------------------------------------------------------------------
# Runtime patches, run against stand-ins for Halo's scripts
# ---------------------------------------------------------------------------


def _teardown(function):
    def wrapped():
        wrapped.calls += 1
        return function()

    wrapped.calls = 0
    return wrapped


class _Client:
    def __init__(self):
        self.pushes: list[dict] = []
        self._open: dict = {}

    def scope_co_load_groups(self, names):
        list(names)

    def update_named_param(self, name, weights, *, owned=False):
        self._open[name] = weights.detach().clone()

    def finish_weight_update(self):
        self.pushes.append(self._open)
        self._open = {}

    def abort_weight_update(self):
        self._open = {}


class _OnlineTrainer:
    """Binds its push at construction, as ``DistributedOnlineGRPOTrainer`` does."""

    def __init__(self, model, reward_funcs):
        self.model, self.reward_funcs = model, reward_funcs
        self.accelerator = types.SimpleNamespace(is_main_process=True)
        self.vllm_generation = types.SimpleNamespace(vllm_client=_Client())
        self.vllm_generation.sync_weights = types.MethodType(type(self)._distributed_sync_weights, self)

    def _distributed_sync_weights(self):
        client = self.vllm_generation.vllm_client
        for name, param in self.model.named_parameters():
            client.update_named_param(name, param.data)
        client.finish_weight_update()


def _online_script(log: dict):
    """The calls of ``scripts/training/grpo/online.py``'s ``main``, in its order."""
    module = types.ModuleType("fake_online_script")
    module.load_model_and_tokenizer = lambda *a, **k: (probe.build_toy_probe_model(0).model, _Tokenizer())
    module.build_trl_reward_functions = lambda terms, graders, **k: (["halo accuracy reward"], [1.0])
    module.with_distributed_teardown = _teardown

    def run_trainer(trainer, context, **kwargs):
        trainer.vllm_generation.sync_weights()          # the first push of a run
        log["trained"] = True

    def main():
        log["argv"] = list(sys.argv)
        model, tokenizer = module.load_model_and_tokenizer("context", "config")
        reward_funcs, weights = module.build_trl_reward_functions(
            ["accuracy term"], {"graders": 1}, reference_column="answer"
        )
        log["trainer"] = _OnlineTrainer(model, reward_funcs)
        module.run_trainer(log["trainer"], "context", method_name="RLVR Online GRPO")

    module.run_trainer, module.main = run_trainer, main
    return module


def test_path_a_wires_wrap_reward_dense_sync_and_snapping_sync(tmp_path):
    log: dict = {}
    module = _online_script(log)
    halo, _ = _online()
    halo["output_dir"] = str(tmp_path / "out")
    plan = {"arm": "flagship", "quantizer": TOY_QUANTIZER, "output_dir": halo["output_dir"]}
    originals = (module.load_model_and_tokenizer, module.build_trl_reward_functions, module.run_trainer)
    enabled = []
    argv_before = list(sys.argv)
    state = grpo.run_path_a(
        halo,
        plan,
        ["--max_steps=3"],
        module=module,
        enable_sync=lambda: enabled.append("dense gemma4 sync") or {"changed": True},
        enable_attn=lambda: enabled.append("per-tower attention") or {"changed": True},
    )
    trainer = log["trainer"]
    assert enabled == ["dense gemma4 sync", "per-tower attention"]            # each once, before the load
    assert state["sync"] == {"changed": True} and state["gemma4_attn"] == {"changed": True}
    assert log["trained"] and module.with_distributed_teardown is _teardown

    # The student was wrapped after Halo's loader returned it.
    wrapped = [m for m in trainer.model.modules() if isinstance(m, STEQuantizedLinear)]
    assert len(wrapped) == 24 and state["manifest"]["wrap"]["num_wrapped_modules"] == 24

    # The reward is the arm's, built on the tokenizer the loader returned, not Halo's configured term.
    (reward_fn,) = trainer.reward_funcs
    assert reward_fn is state["reward_fn"] and reward_fn.__name__ == "edgethink_flagship_reward"
    assert reward_fn(completions=["x"], answer=["4"], completion_ids=[[CORRECT] * 3072]) == [0.875]

    # The push went out snapped, and was verified.
    assert trainer.snapped_weight_pushes == 1
    sent = trainer.vllm_generation.vllm_client.pushes[0]
    name = "model.language_model.layers.0.self_attn.q_proj.weight"
    master = dict(trainer.model.named_parameters())[name]
    on_grid = snap_weight(master, group_size=TOY_QUANTIZER["group_size"]).snapped_weight
    assert torch.equal(sent[name], on_grid) and not torch.equal(sent[name], master)

    # Halo's script got its own config path and overrides, and is left as it was found.
    assert log["argv"][0] == "scripts/training/grpo/online.py" and log["argv"][2:] == ["--max_steps=3"]
    passed = yaml.safe_load(Path(log["argv"][1]).read_text(encoding="utf-8"))
    assert "edgethink" not in passed and passed["scale_rewards"] == "batch"
    assert REPO_ROOT not in Path(log["argv"][1]).resolve().parents
    assert (module.load_model_and_tokenizer, module.build_trl_reward_functions, module.run_trainer) == originals
    assert sys.argv == argv_before


def test_runtime_patch_refuses_a_script_it_does_not_fit():
    module = _online_script({})
    del module.build_trl_reward_functions
    with pytest.raises(RuntimeError, match="build_trl_reward_functions"):
        common.run_patched_script(module, [], {"build_trl_reward_functions": lambda original: original})
    with pytest.raises(RuntimeError, match="main"):
        common.run_patched_script(types.ModuleType("empty"), [], {})

    # A failing run still restores the script's names and sys.argv.
    module = _online_script({})
    original = module.load_model_and_tokenizer

    def failing(original_loader):
        def load(*args, **kwargs):
            raise OSError("no such checkpoint")

        return load

    argv_before = list(sys.argv)
    with pytest.raises(OSError):
        common.run_patched_script(module, ["x"], {"load_model_and_tokenizer": failing})
    assert module.load_model_and_tokenizer is original and sys.argv == argv_before

    # The wrapper refuses a model whose layer count is not the expected one.
    with pytest.raises(RuntimeError, match="expected exactly 258"):
        common.wrap_student(probe.build_toy_probe_model(0).model)


class _Split:
    """Halo's tokenized offline dataset as the launcher reads it: one row per completion."""

    def __init__(self, groups: list[list[float]]):
        self.columns = {
            "group_id": [index for index, group in enumerate(groups) for _ in group],
            "group_size": [len(group) for group in groups for _ in group],
            "advantage": [advantage for group in groups for advantage in group],
        }
        self.column_names = [*self.columns, REFERENCE_COLUMN]  # Halo's run-start sweep adds its scores

    def __getitem__(self, name):
        return self.columns[name]

    def __len__(self):
        return len(self.columns["group_id"])


def test_offline_rows_have_uniform_message_keys():
    # One completion with a thought and one without: before this, the second message had no reasoning_content
    # key, `datasets` 5 typed the column as free-form JSON, and Halo's map stored each rendered completion one
    # character at a time (the first offline GRPO smoke run on the real model).
    bare = {"text": "\\boxed{4}<turn|>", "num_tokens": 9, "truncated": False}
    group = _group(0, [(True, 900), (False, 400), (True, 3072)])
    group["completions"].append(bare)
    (row,) = grpo.build_offline_rows([group], "flagship")
    messages = [completion[0] for completion in row["completions"]]
    assert {tuple(message) for message in messages} == {("role", "content", "reasoning_content")}
    assert messages[0]["reasoning_content"] == "reasoning" and messages[3]["reasoning_content"] is None
    assert messages[3]["content"] == "\\boxed{4}" and all(isinstance(reward, float) for reward in row["rewards"])
    assert {tuple(message) for message in row["prompt"]} == {("role", "content")}

    grpo.require_uniform_messages([row])
    missing = {**row, "completions": [[{"role": "assistant", "content": "x"}], *row["completions"][1:]]}
    with pytest.raises(ValueError, match="completions message has keys"):
        grpo.require_uniform_messages([missing])
    extra = {**row, "prompt": [{"role": "user", "content": "x", "name": "n"}]}
    with pytest.raises(ValueError, match="prompt message has keys"):
        grpo.require_uniform_messages([extra])
    parts = {**row, "prompt": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]}
    with pytest.raises(ValueError, match="must be text"):
        grpo.require_uniform_messages([parts])


def test_a_rollout_cut_inside_its_thought_keeps_the_thought_and_renders_as_sampled():
    pytest.importorskip("jinja2")
    from evaluation import gemma4_tokenizer as templates  # noqa: PLC0415

    cut = {"text": f"{THOUGHT_START}Trying x = 3, then", "num_tokens": 8192, "truncated": True}
    group = _group(0, [(True, 900), (False, 400), (True, 3072)])
    group["completions"].append(cut)
    (row,) = grpo.build_offline_rows([group], "control")
    message = row["completions"][3][0]
    assert message == {"role": "assistant", "content": "", "reasoning_content": "Trying x = 3, then"}
    assert row["rewards"][3] == 0.0
    template = templates.EDGETHINK_TRAIN_TEMPLATE.read_bytes().decode("utf-8").replace("\r\n", "\n")
    render = templates.compile_chat_template(template).render
    prompt = [{"role": "user", "content": "What is 2+2?"}]
    rendered = render(messages=[*prompt, message], bos_token="<bos>")
    # The sampled text, then closers the cut at max_completion_length removes: the thought is no longer dropped.
    assert f"<|turn>model\n{cut['text']}<channel|>" in rendered


def test_alignment_classes_tell_framing_from_lost_text():
    vocabulary = {1: "<|turn>model\n", 2: "<|channel>thought\n", 3: "Try", 4: " 3", 5: "<channel|>", 6: "x=3",
                  7: "<turn|>", 8: "\n", 9: " Try", 10: "Try 3", 11: "<eos>"}  # fmt: skip

    def decode(ids):
        return "".join(vocabulary[token] for token in ids)

    def classify(halo, engine, finished=True):
        return grpo.classify_completion_tokens(halo, engine, [1], finished=finished, decode=decode)

    sampled = [2, 3, 4, 5, 6]
    assert classify([1, *sampled, 7, 8], sampled) == "exact"                     # the closer is framing
    assert classify([1, *sampled, 7, 11], sampled) == "exact"
    assert classify([1, 2, 10, 5, 6, 7], sampled) == "retokenized"              # "Try 3" in one token
    assert classify([1, 2, 3, 4, 5, 7], [2, 3, 4]) == "closed_thought"         # stopped inside the thought
    assert classify([1, 2, 3, 4, 5, 7], [2, 3, 4, 8]) == "whitespace"          # and the template trimmed a "\n"
    assert classify([1, 7], [2, 3, 4]) == "structural"                         # the thought did not reach the row
    assert classify([1, 6, 7], sampled) == "structural"                        # only the answer did
    assert classify([7, *sampled], sampled) == "structural"                    # no model-turn header
    cut = [2, 3, 4, 3, 4, 3, 4]
    assert classify([1, *cut[:-1]], cut, finished=False) == "exact"            # the header took a slot
    assert classify([1, 7], cut, finished=False) == "structural"
    assert set(grpo.ALIGNMENT_FAILING) <= set(grpo.ALIGNMENT_CLASSES)


def test_a_completion_without_a_thought_renders_the_same_with_and_without_the_key():
    pytest.importorskip("jinja2")
    from evaluation import gemma4_tokenizer as templates  # noqa: PLC0415

    template = templates.EDGETHINK_TRAIN_TEMPLATE.read_bytes().decode("utf-8").replace("\r\n", "\n")
    prompt = [{"role": "user", "content": "What is 2+2?\n\nPut your final answer in \\boxed{}."}]
    answer = {"role": "assistant", "content": "\\boxed{4}"}
    # Halo passes no enable_thinking; the pinned template then renders thinking on.
    render = templates.compile_chat_template(template).render
    with_none = render(messages=[*prompt, {**answer, "reasoning_content": None}], bos_token="<bos>")
    assert with_none == render(messages=[*prompt, answer], bos_token="<bos>")
    assert with_none.endswith("<|turn>model\n\\boxed{4}<turn|>\n")          # no thought channel for a bare answer
    thought = render(messages=[*prompt, {**answer, "reasoning_content": "Adding."}], bos_token="<bos>")
    assert thought.endswith("<|turn>model\n<|channel>thought\nAdding.<channel|>\\boxed{4}<turn|>\n")


def test_the_tokenized_advantages_are_checked_against_the_batch_scaled_ones():
    rewards = [[1.0, 0.875, 0.0, 0.5], [0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0], [1.0, 0.875, 0.0, 0.5]]
    rows = [{"rewards": group} for group in rewards]
    calculator = grpo.BatchScaledGroupAdvantages.from_reward_groups(rewards)
    ours = [calculator(group) for group in rewards]
    calls = calculator.calls

    # Training holds three groups in any order, evaluation one; Halo dropped the group of equal rewards.
    check = grpo.verify_offline_advantages([_Split([ours[3], ours[1]]), _Split([ours[0]])], rows, calculator)
    assert check["groups_checked"] == 3 and check["rows_checked"] == 12 and check["groups_not_tokenized"] == 1
    assert check["groups_with_equal_rewards"] == 1 and check["divisor"] == calculator.divisor
    assert calculator.calls == calls                                    # the check does not count as a use

    # Halo's own per-group z-score of the same rewards is refused: the replacement did not apply.
    z_scored = [((torch.tensor(g) - torch.tensor(g).mean()) / torch.tensor(g).std()).tolist() for g in rewards[:2]]
    with pytest.raises(RuntimeError, match="did not apply"):
        grpo.verify_offline_advantages([_Split(z_scored)], rows, calculator)
    # A group cannot be matched twice: the dataset holds this reward pattern once.
    with pytest.raises(RuntimeError, match="did not apply"):
        grpo.verify_offline_advantages([_Split([ours[1], ours[1]])], rows, calculator)
    with pytest.raises(RuntimeError, match="rows for a group of"):
        short = _Split([ours[1]])
        short.columns["group_size"] = [8, 8, 8, 8]
        grpo.verify_offline_advantages([short], rows, calculator)
    with pytest.raises(RuntimeError, match="holds no group"):
        grpo.verify_offline_advantages([_Split([])], rows, calculator)
    unreadable = _Split([ours[1]])
    unreadable.column_names = ["group_id", "group_size"]
    with pytest.raises(RuntimeError, match="cannot be checked"):
        grpo.verify_offline_advantages([unreadable], rows, calculator)


def test_path_b_scores_rollouts_and_patches_the_offline_tokenizer(tmp_path):
    groups = [_group(i, [(True, 900), (True, 3072), (False, 400), (True, 6144)]) for i in range(5)]
    rollouts = _write(tmp_path / "rollouts.jsonl", groups)
    group_rows = _fake_group_rows()
    halo_original = group_rows.compute_group_advantages
    log: dict = {"trained": 0}

    module = _fake_offline_script(group_rows, log)
    run_trainer = module.run_trainer
    offline_halo, _ = common.load_recipe(RECIPES / "grpo_path_b_offline.yaml")
    plan = {"arm": "flagship", "quantizer": TOY_QUANTIZER, "output_dir": str(tmp_path / "out-flagship")}
    attn = {"changed": True, "wrapped": ["auto_load_model"]}
    state = grpo.run_path_b(
        offline_halo, plan, rollouts, [], module=module, group_rows=group_rows, enable_attn=lambda: attn,
        reference_column=REFERENCE_COLUMN,
    )
    assert state["separate_reference_loaded"] is False                       # the run-start sweep is the reference
    assert state["reference_check"]["column"] == REFERENCE_COLUMN
    assert state["gemma4_attn"] is attn                                      # switched on before Halo loads a model

    assert log["rows"][0]["rewards"] == [1.0, 0.875, 0.0, 0.5] and len(log["rows"]) == 5
    assert log["config"]["dataset"] == [state["dataset"]] and "edgethink" not in log["config"]
    assert len([m for m in log["model"].modules() if isinstance(m, STEQuantizedLinear)]) == 24
    reference = batch_normalized_grpo_advantages([1.0, 0.875, 0.0, 0.5] * 5, 4, std_floor=0.05)["advantages"]
    ours = torch.tensor([a for group in log["advantages"] for a in group])
    assert (ours - reference).abs().max().item() <= 1e-7                       # Halo's tokenizer got our advantages
    assert group_rows.compute_group_advantages is halo_original               # and Halo's function is back afterwards
    sidecar = json.loads((tmp_path / "out-flagship" / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))
    assert sidecar["quantizer"]["bits"] == 3 and sidecar["arm"] == "flagship"

    control = grpo.run_path_b(
        offline_halo, {**plan, "arm": "control", "output_dir": str(tmp_path / "out-control")}, rollouts, [],
        module=module, group_rows=group_rows, enable_attn=lambda: attn, reference_column=REFERENCE_COLUMN,
    )  # fmt: skip
    assert log["rows"][0]["rewards"] == [1.0, 1.0, 0.0, 1.0] and control["dataset"] != state["dataset"]
    assert state["advantages_check"]["groups_checked"] == 5 and state["advantages_check"]["rows_checked"] == 20
    assert log["trained"] == 2 and module.run_trainer is run_trainer        # checked, trained, and restored

    # A tokenized dataset that holds other advantages (Halo's own function ran in a worker process, or a cached
    # tokenization was read back) stops the run before its first step.
    log["stored_advantages"] = [[0.5, -0.5, 1.5, -1.5]] * 5
    with pytest.raises(RuntimeError, match="did not apply"):
        grpo.run_path_b(
            offline_halo, plan, rollouts, [], module=module, group_rows=group_rows, enable_attn=lambda: attn,
            reference_column=REFERENCE_COLUMN,
        )
    assert log["trained"] == 2 and group_rows.compute_group_advantages is halo_original


def _fake_offline_script(group_rows, log, *, reference=None, precompute=True):
    """Halo's offline script as the launcher patches it: a loader, the KL reference loader, the run."""
    module = types.ModuleType("fake_offline_script")
    module.load_model_and_tokenizer = lambda *a, **k: (probe.build_toy_probe_model(0).model, _Tokenizer())
    module._load_kl_reference = lambda *a, **k: reference

    def run_trainer(trainer, context, **kwargs):
        log["trained"] += 1

    module.run_trainer = run_trainer

    def main():
        config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in Path(config["dataset"][0]).read_text(encoding="utf-8").splitlines()]
        log["rows"], log["config"] = rows, config
        log["model"], _ = module.load_model_and_tokenizer("context", "config")
        log["reference"] = module._load_kl_reference("args", "context")
        log["advantages"] = group_rows.tokenize_offline_grpo_rows({"rewards": [row["rewards"] for row in rows]})
        stored = log.get("stored_advantages") or log["advantages"]
        trainer = types.SimpleNamespace(
            train_dataset=_Split(stored[:4]), eval_dataset=_Split(stored[4:]), _precompute_reference=precompute,
            ref_model=None, add_callback=lambda callback: None, state=types.SimpleNamespace(global_step=0),
            args=types.SimpleNamespace(output_dir=config["output_dir"], save_strategy="steps", save_steps=500),
        )
        module.run_trainer(trainer, "context", method_name="Offline GRPO")

    module.main = main
    return module


def test_path_b_keeps_the_kl_reference_on_the_wrapped_policy(tmp_path):
    rollouts = _write(tmp_path / "r.jsonl", [_group(i, [(True, 900), (False, 400), (True, 3072), (True, 700)])
                                              for i in range(5)])  # fmt: skip
    offline_halo, _ = common.load_recipe(RECIPES / "grpo_path_b_offline.yaml")
    plan = {"arm": "control", "quantizer": TOY_QUANTIZER, "output_dir": str(tmp_path / "out-control")}

    def run(**script):
        group_rows = _fake_group_rows()
        return grpo.run_path_b(
            offline_halo, plan, rollouts, [], module=_fake_offline_script(group_rows, log, **script),
            group_rows=group_rows, enable_attn=lambda: {"changed": True}, reference_column=REFERENCE_COLUMN,
        )  # fmt: skip

    log: dict = {"trained": 0}
    with pytest.raises(RuntimeError, match="separate KL reference model"):     # Halo loaded unsnapped weights
        run(reference=torch.nn.Linear(2, 2))
    with pytest.raises(RuntimeError, match="does not sweep a run-start reference"):
        run(precompute=False)
    assert log["trained"] == 0

    trainer = types.SimpleNamespace(
        train_dataset=_Split([[0.5, -0.5]]), eval_dataset=None, _precompute_reference=True, ref_model=None
    )
    assert grpo.verify_run_start_reference(trainer, REFERENCE_COLUMN)["training_rows"] is not None
    trainer.ref_model = torch.nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match="still holds a reference model"):
        grpo.verify_run_start_reference(trainer, REFERENCE_COLUMN)
    trainer.ref_model = None
    with pytest.raises(RuntimeError, match="carry no 'other_column'"):
        grpo.verify_run_start_reference(trainer, "other_column")


def test_path_b_runs_through_the_staged_runner(tmp_path):
    rollouts = _write(tmp_path / "r.jsonl", [_group(i, [(True, 900), (False, 400), (True, 3072), (True, 700)])
                                              for i in range(5)])  # fmt: skip
    offline_halo, _ = common.load_recipe(RECIPES / "grpo_path_b_offline.yaml")
    plan = {"arm": "control", "quantizer": TOY_QUANTIZER, "output_dir": str(tmp_path / "out-control")}
    group_rows, log = _fake_group_rows(), {"trained": 0}
    with pytest.raises(common.RecipeError, match="--stop-at-step 0 needs"):     # the staged runner is in the chain
        grpo.run_path_b(
            offline_halo, plan, rollouts, [], module=_fake_offline_script(group_rows, log), group_rows=group_rows,
            enable_attn=lambda: {"changed": True}, reference_column=REFERENCE_COLUMN, stop_at_step=0,
        )  # fmt: skip
    assert log["trained"] == 0


def test_the_b1_recipe_binds_its_quantizer_and_start_and_refuses_partial_or_wrong_settings():
    halo, edge = common.load_recipe(RECIPES / "grpo_path_b_b1_step600.yaml")
    plans = {arm: grpo.validate_grpo_recipe(halo, edge, arm, "b") for arm in grpo.ARMS}
    for plan in plans.values():
        assert plan["exploratory"] == "pilot_b1_w4_attn_down_act"
        assert plan["start_checkpoint"] == halo["model_name_or_path"] == (
            "/mnt/halo/runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600"
        )
        assert plan["start_snap_sha256"].startswith("33ed86c4")
        assert plan["shared_settings"]["kl_beta"] == 0.02 and plan["shared_settings"]["dataset_num_proc"] == 1
    assert plans["control"]["shared_settings"] == plans["flagship"]["shared_settings"]
    assert {key for key in plans["control"] if plans["control"][key] != plans["flagship"][key]} == {"arm", "reward"}
    offline_halo, offline_edge = common.load_recipe(RECIPES / "grpo_path_b_offline.yaml")
    assert {k: v for k, v in halo.items() if k not in ("model_name_or_path", "output_dir")} == {
        k: v for k, v in offline_halo.items() if k not in ("model_name_or_path", "output_dir")
    }  # the B1 recipe changes the start and nothing GRPO does

    control, flagship = ({**edge, "arm": "control"}, {**edge, "arm": "flagship"})
    grpo.assert_arm_parity((halo, control), ({**halo, "output_dir": "elsewhere"}, flagship))
    for key, value in (("start_snap_sha256", "0" * 64), ("exploratory_quantizer", "configs/other.json")):
        with pytest.raises(common.RecipeError, match=f"edgethink.{key}"):
            grpo.assert_arm_parity((halo, control), (halo, {**flagship, key: value}))
    with pytest.raises(common.RecipeError, match="learning_rate"):
        grpo.assert_arm_parity((halo, control), ({**halo, "learning_rate": 2e-6}, flagship))

    def problems(halo_part, edge_part):
        with pytest.raises(common.RecipeError) as error:
            grpo.validate_grpo_recipe(halo_part, edge_part, "control", "b")
        return " | ".join(error.value.problems)

    assert "all of" in problems(halo, {k: v for k, v in edge.items() if k != "start_snap_sha256"})
    assert "is not edgethink.start_checkpoint" in problems({**halo, "model_name_or_path": "stock"}, edge)
    assert "SHA-256" in problems(halo, {**edge, "start_snap_sha256": "33ed86c4"})
    assert "edgethink.exploratory_quantizer" in problems(halo, {**edge, "exploratory_quantizer": "absent.json"})
    assert "path b only" in " | ".join(
        pytest.raises(common.RecipeError, grpo.validate_grpo_recipe, halo, edge, "control", "a").value.problems
    )
    assert "exploratory" not in grpo.validate_grpo_recipe(offline_halo, offline_edge, "control", "b")


def test_the_b1_loader_checks_the_clip_file_the_lineage_and_the_start_snap(tmp_path):
    cases_file = Path(__file__).with_name("test_fixed_clip.py")
    spec_file = importlib.util.spec_from_file_location("fixed_clip_cases", cases_file)
    cases = importlib.util.module_from_spec(spec_file)
    spec_file.loader.exec_module(cases)
    reference = cases._calibrate(tmp_path, "w4_attn_down_act")
    spec = fixed_clip.load_exploratory_quantizer(reference["config_path"])
    quantizer = {**common.QUANTIZER, "expected_wrapped_linears": 7 * cases.LAYERS}
    quantizer["allowed_target_prefixes"] = ["layers"]

    trained = tmp_path / "pilot"                       # the pilot that made the start checkpoint, fresh from stock
    state: dict = {}
    common.exploratory_loader(common.wrapping_loader(lambda: (cases._stock(), None), quantizer, state), spec, state,
                              (trained, {"stage": "qad"}))()  # fmt: skip
    start_digest = fixed_clip.wrapped_snap_sha256(state["model"])
    checkpoint = trained / "pinned" / "checkpoint-600"
    checkpoint.mkdir(parents=True)
    (checkpoint / common.QUANTIZER_SIDECAR).write_bytes((trained / common.QUANTIZER_SIDECAR).read_bytes())

    def launch(expected, resume=None, start=checkpoint, use_spec=spec, out=None):
        state: dict = {}
        plan = {"quantizer": quantizer, "start_checkpoint": str(start), "start_snap_sha256": expected}
        halo = {"resume_from_checkpoint": str(resume)} if resume else {}
        out = out or tmp_path / f"grpo_{len(list(tmp_path.iterdir()))}"
        loader = grpo.policy_loader(lambda: (cases._stock(), None), halo, plan, use_spec, state, (out, {"arm": "c"}))
        loader()
        return state, out

    state, out = launch(start_digest)
    assert state["start_snap_check"] == "equal to the start checkpoint's snap"
    sidecar = json.loads((out / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))
    assert sidecar["quantizer"]["exploratory"] == "w4_attn_down_act" and sidecar["arm"] == "c"
    assert sidecar[common.STEP0_SNAP_KEY] == spec["reference_snapped_decoder_linear_sha256"]
    assert sidecar[common.START_SNAP_KEY] == start_digest and sidecar["start_checkpoint"] == str(checkpoint)
    with pytest.raises(ValueError, match="a run starts only from the weights"):
        launch("f" * 64)
    elsewhere = tmp_path / "other-arm" / "checkpoint-1"
    elsewhere.mkdir(parents=True)
    with pytest.raises(ValueError, match="a run resumes only from its own"):
        launch(start_digest, resume=elsewhere)
    (out / "checkpoint-1").mkdir()                     # a resume of that run: its sidecar records the start
    resumed, _ = launch(start_digest, resume=out / "checkpoint-1", out=out)
    assert resumed["start_snap_check"].startswith("not compared")
    with pytest.raises(ValueError, match="is not a checkpoint of this run"):
        launch("f" * 64, resume=out / "checkpoint-1", out=out)  # another start
    foreign = tmp_path / "foreign_run"                 # a run directory holding the pilot's sidecar: no GRPO start
    (foreign / "checkpoint-1").mkdir(parents=True)
    pilot_sidecar = (checkpoint / common.QUANTIZER_SIDECAR).read_bytes()
    (foreign / "checkpoint-1" / common.QUANTIZER_SIDECAR).write_bytes(pilot_sidecar)
    with pytest.raises(ValueError, match="is not a checkpoint of this run"):
        launch(start_digest, resume=foreign / "checkpoint-1", out=foreign)
    locked = {"quantizer": quantizer, "output_dir": str(tmp_path / "locked")}
    with pytest.raises(ValueError, match="records the exploratory quantizer"):
        grpo.policy_loader(lambda: (cases._stock(), None), {"model_name_or_path": str(checkpoint)}, locked, None,
                           {}, (tmp_path / "locked", {}))  # fmt: skip
    bare = tmp_path / "bare" / "checkpoint-600"
    bare.mkdir(parents=True)
    with pytest.raises(ValueError, match="do not say how they are snapped"):
        launch(start_digest, start=bare)
    tampered = {**spec, "clip_factors": {**spec["clip_factors"], "sha256": "0" * 64}}
    with pytest.raises(ValueError):                    # the clip file is checked before anything is snapped
        launch(start_digest, use_spec=tampered)


def test_the_amended_format_floor_passes_b1_rollouts_and_refuses_below_75_percent(tmp_path, capsys):
    recipe = str(RECIPES / "grpo_path_b_b1_step600.yaml")

    def rollouts(name, invalid):
        groups = [_group(i, [(True, 800), (False, 900), (True, 3000), (False, 700)]) for i in range(10)]
        for index in range(invalid):
            groups[index // 4]["completions"][index % 4]["text"] = "an answer that never closes its thought"
        return str(_write(tmp_path / name, groups))

    for arm in grpo.ARMS:
        arguments = [recipe, "--arm", arm, "--path", "b", "--readiness-gate-only", "--rollouts"]
        assert grpo.main(arguments + [rollouts("eight.jsonl", 8)]) == 0           # 32 of 40 valid: 0.80
        assert grpo.main(arguments + [rollouts("ten.jsonl", 10)]) == 0            # 30 of 40: 0.75, inclusive
        assert grpo.main(arguments + [rollouts("eleven.jsonl", 11)]) == grpo.READINESS_FAILED_EXIT   # 0.725
    assert "FAIL: ['valid_format_rate']" in capsys.readouterr().out


def test_a_run_off_the_active_grid_is_labelled_and_leaves_the_lock_alone(capsys):
    recipe = str(RECIPES / "qad_w3_g64.yaml")

    def planned(*arguments):
        assert qad.main([recipe, "--dry-run-config", *arguments]) == 0
        printed = capsys.readouterr().out
        return json.loads(printed[: printed.rindex("}") + 1])

    diagnostic = planned("--exploratory-group-size", "32")
    assert diagnostic["quantizer"]["group_size"] == 32 and diagnostic["quantizer"]["bits"] == 3
    assert diagnostic["exploratory"] == "group_size 32: a diagnostic, not the active W3 g=64 grid"
    assert "the pre-registered ablation grid" in planned("--exploratory-group-size", "128")["exploratory"]
    assert common.QUANTIZER["group_size"] == 64                                # the lock itself is untouched
    assert "exploratory" not in planned()
    # The ablation recipe run back on the active grid carries no label.
    assert qad.main([str(RECIPES / "qad_w3_g128.yaml"), "--dry-run-config", "--exploratory-group-size", "64"]) == 0
    printed = capsys.readouterr().out
    assert "exploratory" not in json.loads(printed[: printed.rindex("}") + 1])
    # A recipe cannot ask for another grid: only distillation may name the pre-registered one, and nothing else.
    assert common.ABLATION_GROUP_SIZES == (128,)
    assert common.quantizer_settings({"quantizer": {"group_size": 128}}, allow_ablation=True)["group_size"] == 128
    for asked, allowed in ((128, False), (32, True), (32, False)):
        with pytest.raises(common.RecipeError, match="frozen value is 64"):
            common.quantizer_settings({"quantizer": {"group_size": asked}}, allow_ablation=allowed)
    with pytest.raises(common.RecipeError, match="frozen value"):
        common.quantizer_settings({"quantizer": {"group_size": 128, "bits": 4}}, allow_ablation=True)
    offline = common.load_recipe(RECIPES / "grpo_path_b_offline.yaml")
    with pytest.raises(common.RecipeError, match="group_size"):
        grpo.validate_grpo_recipe(offline[0], {**offline[1], "quantizer": {"group_size": 128}}, "flagship", "b")
    assert common.off_grid_label(common.QUANTIZER) is None
    assert qad.main([recipe, "--dry-run-config", "--exploratory-group-size", "0"]) == 2


def test_qad_halo_mode_wraps_the_student_halo_loads(tmp_path):
    log: dict = {}
    module = types.ModuleType("fake_teacher_distill_script")
    # Halo's own return type (halo/entrypoints/model_setup.py, PolicyLoad): a named tuple of four fields, which is
    # a tuple and must not be unpacked as a pair.
    policy_load = collections.namedtuple("PolicyLoad", ["model", "processing_class", "tokenizer", "is_vlm"])
    module.load_policy_model = lambda *a, **k: policy_load(probe.build_toy_probe_model(0).model, "proc", "tok", False)
    module.with_distributed_teardown = _teardown
    halo_run_trainer = module.run_trainer = lambda trainer, context, **k: None   # replaced for the run's stages

    def main():
        # Halo checks here, before it loads a model, that the output directory is empty.
        log["output_dir_before_load"] = sorted(path.name for path in (tmp_path / "qad").glob("*"))
        policy = module.load_policy_model("context", "config")
        log["student"], log["argv"] = policy.model, list(sys.argv)
        log["run_trainer_replaced"] = module.run_trainer is not halo_run_trainer

    module.main = main
    halo, _ = common.load_recipe(RECIPES / "qad_w3_g64.yaml")
    plan = {"mode": "halo_trainer", "quantizer": TOY_QUANTIZER, "output_dir": str(tmp_path / "qad")}
    attn = {"changed": True, "wrapped": ["auto_load_model"]}
    state = qad.run_halo_trainer(halo, plan, ["--max_steps=2"], module=module, enable_attn=lambda: attn)
    assert state["gemma4_attn"] is attn
    assert log["output_dir_before_load"] == []          # the sidecar is written after the load, not at launch
    assert log["run_trainer_replaced"] and module.run_trainer is halo_run_trainer     # and restored afterwards
    assert len([m for m in log["student"].modules() if isinstance(m, STEQuantizedLinear)]) == 24
    assert state["tokenizer"] == "tok" and log["argv"][2:] == ["--max_steps=2"]
    trainable = [n for n, p in log["student"].named_parameters() if p.requires_grad]
    assert len(trainable) == 24 and all("_proj.weight" in name for name in trainable)   # master weights only
    passed = yaml.safe_load(Path(log["argv"][1]).read_text(encoding="utf-8"))
    assert passed["distill_loss"] == "kl_divergence" and passed["distill_topk"] == 64
    assert passed["save_only_model"] is False
    sidecar = json.loads((tmp_path / "qad" / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))
    assert sidecar["checkpoint_weights"] == "bf16_master_shadow"


# ---------------------------------------------------------------------------
# Cached-teacher QAD: resumable to the bit
# ---------------------------------------------------------------------------


def _teacher_cache(directory: Path, traces: int = 6) -> TeacherCacheReader:
    teacher = probe.build_toy_probe_model(0)           # BF16, not wrapped
    generator = torch.Generator().manual_seed(5)
    with TeacherCacheWriter(directory, top_k=64, traces_per_shard=4) as writer:
        for index in range(traces):
            body = torch.randint(110, 160, (10 + index,), generator=generator).tolist()
            ids = torch.tensor([body[:4] + body[4:] + [106]])
            hidden = teacher.hidden_fn(ids, torch.ones_like(ids))
            scores = score_teacher_chunked(
                hidden, ids[:, 1:], teacher.lm_head, final_norm=None, softcap=teacher.softcap, top_k=64
            )
            mask = build_completion_mask(ids, torch.tensor([4]), [1, 106, 50], 0)
            writer.add_trace(ids[0], 4, mask[0], scores.entropy[0], scores.topk_logprobs[0], scores.topk_indices[0])
    return TeacherCacheReader(directory)


def _student():
    adapter = probe.build_toy_probe_model(0)
    common.wrap_student(adapter.model, TOY_QUANTIZER)
    return adapter


def test_cached_teacher_qad_resumes_bit_for_bit(tmp_path, record_metric):
    reader = _teacher_cache(tmp_path / "cache")
    settings = {"steps": 6, "learning_rate": 1e-3, "save_every": 2, "seed": 3, "chunk_size": 7}
    settings["quantizer"] = TOY_QUANTIZER

    continuous = _student()
    full = qad.run_cached_teacher_qad(continuous, reader, tmp_path / "full", **settings)
    assert full["first_step"] == 0 and len(full["losses"]) == 6 and len(set(full["losses"])) == 6
    assert [Path(p).name for p in full["checkpoints"]] == ["qad_step_2.pt", "qad_step_4.pt", "qad_step_6.pt"]

    resumed = _student()               # a fresh model: nothing survives but the checkpoint file
    checkpoint = tmp_path / "full" / "qad_step_2.pt"
    rest = qad.run_cached_teacher_qad(resumed, reader, tmp_path / "resumed", resume_from=checkpoint, **settings)
    assert rest["first_step"] == 2 and rest["losses"] == full["losses"][2:]
    for (name, a), (_, b) in zip(continuous.model.named_parameters(), resumed.model.named_parameters()):
        assert torch.equal(a, b), name
    record_metric("cached-teacher QAD toy: loss at step 6", full["losses"][-1])

    sidecar = json.loads((tmp_path / "full" / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))
    assert sidecar["quantizer"] == TOY_QUANTIZER and sidecar["mode"] == "cached_teacher"
    # The trace order is a function of the step alone, and covers every trace once per epoch.
    assert sorted(qad.trace_order(6, step, 3) for step in range(6)) == list(range(6))
    assert [qad.trace_order(6, step, 3) for step in range(6)] != [qad.trace_order(6, step, 3) for step in range(6, 12)]
    with pytest.raises(ValueError):
        qad.run_cached_teacher_qad(_student(), reader, tmp_path / "x", **{**settings, "steps": 0})


def test_wrap_student_uses_the_frozen_quantizer():
    assert common.QUANTIZER == {
        "bits": 3,
        "group_size": 64,
        "allowed_target_prefixes": ["model.language_model"],
        "expected_wrapped_linears": 258,
    }
    assert W3_GROUP_SIZE == common.QUANTIZER["group_size"]          # the local evaluation backend wraps the same grid
    model = probe.build_toy_probe_model(0).model
    manifest = common.wrap_student(model, TOY_QUANTIZER)
    assert manifest["wrap"]["bits"] == 3 and manifest["wrap"]["group_size"] == 64
    assert isinstance(model.model.language_model.layers[0].mlp.down_proj, STEQuantizedLinear)
    assert isinstance(model.lm_head, nn.Linear)                              # the head is not a target
