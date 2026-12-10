"""CPU tests of the Modal training/evaluation runner, the two-phase generation flow and the smoke instrumentation.

Nothing here starts a Modal function or loads a model: the runner is imported without ``modal``, the engine is a
stand-in, and the trainer is a stand-in with the attributes the recorder reads.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch

from evaluation.gemma4_tokenizer import GEMMA4_MODEL_ID, GEMMA4_MODEL_REVISION, LocalGemma4Tokenizer
from evaluation.generation import GenerationRequest, GenerationSettings, StoredBackend, ToyBackend, request_row

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import launcher_common as common  # noqa: E402
import offline_generation  # noqa: E402
import run_retention_eval  # noqa: E402
import smoke_compare  # noqa: E402


def _load(name: str, monkeypatch, *, without_modal: bool = True):
    if without_modal:
        monkeypatch.setitem(sys.modules, "modal", None)
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return LocalGemma4Tokenizer.from_pretrained(GEMMA4_MODEL_ID, GEMMA4_MODEL_REVISION, local_files_only=True)
    except Exception:
        pytest.skip("google/gemma-4-E4B-it's tokenizer files are not in the local cache")


# ---------------------------------------------------------------------------
# The runner: workspace guard, paths, job commands
# ---------------------------------------------------------------------------


def test_runner_refuses_another_workspace_and_paths_outside_the_volume(monkeypatch):
    runner = _load("modal_train_eval", monkeypatch)
    assert runner.EXPECTED_PROFILE == "johannabraham72"
    assert runner.require_profile(current="johannabraham72") == "johannabraham72"
    with pytest.raises(SystemExit, match="not 'johannabraham72': nothing was started"):
        runner.require_profile(current="other-workspace")
    assert runner.volume_path("checkpoints/w3_ptq_g128") == "/mnt/halo/checkpoints/w3_ptq_g128"
    for bad in ("", "/etc/passwd", "../outside", "a/../../b", "C:/x"):
        with pytest.raises(ValueError, match="relative to the Volume"):
            runner.volume_path(bad)
    # The sealed benchmarks and everything else local-only stay on this machine.
    assert {"reference", "artifacts", "logs", ".git", "CLAUDE.local.md"} <= set(runner.LOCAL_DIR_IGNORE)
    assert runner.DEFAULT_GPU == "H200" and runner.GPU_MEMORY_MB == 65536
    assert runner.HOPPER_IMAGE.endswith(":hopper-1.3.0") and runner.VLLM_IMAGE.endswith(":vllm-0.32.0-1.3.0")


def test_smoke_job_commands(monkeypatch):
    runner = _load("modal_train_eval", monkeypatch)
    first, resumed, compare = runner.job_commands("qad-smoke", "run1")
    assert first[1].endswith("train_qad.py") and first[2].endswith("recipes/qad_w3_g64.yaml")
    sets = dict(item.split("=", 1) for item in first[first.index("--set") + 1 :: 2])
    assert json.loads(sets["max_steps"]) == 2 and json.loads(sets["save_steps"]) == 1
    assert json.loads(sets["max_length"]) == 4096 and json.loads(sets["save_only_model"]) is False
    assert json.loads(sets["dataset"]) == ["/mnt/halo/datasets/mix_75_25_v4/smoke8.jsonl"]
    assert json.loads(sets["output_dir"]).startswith("/tmp/edgethink_smoke/run1/")   # checkpoints stay off the Volume
    assert first[first.index("--smoke-metrics") + 1] == "/mnt/halo/train_eval/run1/qad_run.json"
    resumed_sets = dict(item.split("=", 1) for item in resumed[resumed.index("--set") + 1 :: 2])
    assert json.loads(resumed_sets["resume_from_checkpoint"]) == "/tmp/edgethink_smoke/run1/qad_run/checkpoint-1"
    assert json.loads(resumed_sets["output_dir"]) != json.loads(sets["output_dir"])   # two step-2 states, kept apart
    assert compare[1].endswith("smoke_compare.py") and "--resumed-checkpoint" in compare

    (grpo,) = runner.job_commands("grpo-smoke", "run1")
    assert grpo[1].endswith("train_grpo.py") and grpo[grpo.index("--path") + 1] == "b"
    assert grpo[grpo.index("--arm") + 1] == "flagship" and "--rollouts" in grpo
    grpo_sets = dict(item.split("=", 1) for item in grpo[grpo.index("--set") + 1 :: 2])
    assert json.loads(grpo_sets["model_name_or_path"]) == "google/gemma-4-E4B-it"
    assert json.loads(grpo_sets["max_steps"]) == 2 and "--preflight-data" not in grpo
    assert grpo[grpo.index("--rollouts") + 1] == "/mnt/halo/datasets/mix_75_25_v4/grpo_fixture_smoke.jsonl"
    # The CPU preflight is the same command with one flag and its own report: same recipe, same settings.
    (preflight,) = runner.job_commands("grpo-preflight", "run1")
    assert "--preflight-data" in preflight and "grpo-preflight" in runner.CPU_JOBS
    assert preflight[preflight.index("--smoke-metrics") + 1] == "/mnt/halo/train_eval/run1/grpo_b_preflight.json"
    strip = lambda command: [a for a in command if a != "--preflight-data" and "grpo_b" not in a]  # noqa: E731
    assert strip(preflight) == strip(grpo)
    assert set(runner.CPU_JOBS) < set(runner.JOBS) and "grpo-smoke" not in runner.CPU_JOBS
    assert runner.job_commands("parse-recipes", "run1")[0][1].endswith("check_recipes.py")
    assert runner.job_commands("export-ptq", "run1")[0][-1] == "/mnt/halo/checkpoints/w3_ptq_g64"
    assert runner.ZERO_SHOT_CHECKPOINT == f"checkpoints/w3_ptq_g{common.QUANTIZER['group_size']}"
    with pytest.raises(ValueError):
        runner.job_commands("generate", "run1")


def _sets_of(command):
    return {
        item.split("=", 1)[0]: json.loads(item.split("=", 1)[1])
        for flag, item in zip(command, command[1:])
        if flag == "--set"
    }


def test_gate4_job_commands(monkeypatch):
    runner = _load("modal_train_eval", monkeypatch)
    assert {"vram-8192", "qad-train", "export-ckpt"} <= set(runner.JOBS)
    assert "export-ckpt" in runner.CPU_JOBS and not {"vram-8192", "qad-train"} & set(runner.CPU_JOBS)
    assert runner.VRAM_LIMIT_BYTES == 130 * 10**9 and runner.DEFAULT_GPU == "H200"

    # The memory check: both trainers at the training length, then the limit.
    qad, grpo, check = runner.job_commands("vram-8192", "run1")
    qad_sets, grpo_sets = _sets_of(qad), _sets_of(grpo)
    assert qad_sets["dataset"] == ["/mnt/halo/datasets/mix_75_25_v4/vram8192_qad.jsonl"]
    assert qad_sets["max_length"] == 8192 and qad_sets["max_steps"] == 3 and qad_sets["save_steps"] == 1
    assert qad_sets["eval_strategy"] == "steps" and qad_sets["per_device_eval_batch_size"] == 1
    assert qad[qad.index("--stop-at-step") + 1] == "2"                # two of three planned steps: the staged stop
    assert grpo[grpo.index("--rollouts") + 1] == "/mnt/halo/datasets/mix_75_25_v4/vram8192_grpo.jsonl"
    assert grpo_sets["max_completion_length"] == 8192 and grpo_sets["max_steps"] == 2
    assert check[check.index("--memory-limit-bytes") + 1] == "130000000000" and "--records" in check
    for command in (qad, grpo):
        assert _sets_of(command)["output_dir"].startswith("/tmp/edgethink_smoke/run1/")

    # The training run changes nothing in the recipe but where the mix is read from.
    (pilot,) = runner.job_commands("qad-train", "run1", stop_at_step=250)
    assert pilot[1].endswith("train_qad.py") and pilot[2].endswith("recipes/qad_w3_g64.yaml")
    assert _sets_of(pilot) == {"dataset": ["/mnt/halo/datasets/mix_75_25_v4/dataset"]}
    assert pilot[pilot.index("--stop-at-step") + 1] == "250"
    assert pilot[pilot.index("--smoke-metrics") + 1] == "/mnt/halo/train_eval/run1/qad_train_to250.json"
    (rest,) = runner.job_commands("qad-train", "run2", resume="runs/qad_w3_g128_v2/checkpoint-250")
    assert "--stop-at-step" not in rest
    assert _sets_of(rest)["resume_from_checkpoint"] == "/mnt/halo/runs/qad_w3_g128_v2/checkpoint-250"
    assert rest[rest.index("--smoke-metrics") + 1] == "/mnt/halo/train_eval/run2/qad_train_toend_from250.json"
    with pytest.raises(ValueError, match="relative to the Volume"):
        runner.job_commands("qad-train", "run3", resume="/etc/passwd")

    (export,) = runner.job_commands(
        "export-ckpt", "run1", model="runs/qad_w3_g128_v2/checkpoint-250", out="checkpoints/qad_w3_g128_step250"
    )
    assert export[export.index("--model") + 1] == "/mnt/halo/runs/qad_w3_g128_v2/checkpoint-250"
    assert export[export.index("--aux-from") + 1] == "google/gemma-4-E4B-it"      # not the training template
    assert export[export.index("--out") + 1] == "/mnt/halo/checkpoints/qad_w3_g128_step250"

    (codes,) = runner.job_commands(
        "compare-codes", "run1", model="checkpoints/qad_w3_g128_step250", out="codes_step250.json"
    )
    assert codes[1].endswith("compare_w3_codes.py") and "compare-codes" in runner.CPU_JOBS
    assert codes[codes.index("--first") + 1] == "/mnt/halo/checkpoints/w3_ptq_g64" and "--group-size" not in codes
    assert codes[codes.index("--second") + 1] == "/mnt/halo/checkpoints/qad_w3_g128_step250"
    assert codes[codes.index("--out") + 1] == "/mnt/halo/train_eval/run1/codes_step250.json"

    # An arm of the learning-rate sweep: its own rate and directory, measured more often, nothing else changed.
    (arm,) = runner.job_commands(
        "qad-train", "run4", stop_at_step=100, lr=1.5e-4, eval_steps=25, save_steps=100, eval_on_start=True
    )
    assert _sets_of(arm) == {
        "dataset": ["/mnt/halo/datasets/mix_75_25_v4/dataset"], "learning_rate": 1.5e-4,
        "output_dir": "/mnt/halo/runs/qad_w3_g64_v4_1.5e-04", "eval_steps": 25, "save_steps": 100,
        "eval_on_start": True,
    }
    assert [runner.learning_rate_tag(rate) for rate in (6e-5, 1.5e-4, 3e-4)] == ["6.0e-05", "1.5e-04", "3.0e-04"]
    # Two arms at one learning rate differ in Adam's beta2 and write to their own directories.
    low, high = (
        runner.job_commands("qad-train", "run6", stop_at_step=100, lr=1.5e-5, beta2=beta2)[0]
        for beta2 in (0.95, 0.999)
    )
    assert _sets_of(low)["adam_beta2"] == 0.95 and _sets_of(high)["adam_beta2"] == 0.999
    assert _sets_of(low)["output_dir"] == "/mnt/halo/runs/qad_w3_g64_v4_1.5e-05_b2-0.95"
    assert _sets_of(high)["output_dir"] == "/mnt/halo/runs/qad_w3_g64_v4_1.5e-05_b2-0.999"
    # The full run from the winner's checkpoint, ended early only if it becomes worse than no training.
    (full,) = runner.job_commands(
        "qad-train", "run7", lr=1.5e-5, beta2=0.999, abort_above=1.0321,
        resume="runs/qad_w3_g128_v3_1.5e-05_b2-0.999/checkpoint-100",
    )
    assert full[full.index("--abort-if-eval-loss-above") + 1] == "1.0321" and "--stop-at-step" not in full
    assert _sets_of(full)["resume_from_checkpoint"].endswith("_1.5e-05_b2-0.999/checkpoint-100")
    assert "eval_steps" not in _sets_of(full) and "save_steps" not in _sets_of(full)     # the recipe's own
    # A diagnostic run: free settings, another group size, and a threshold tied to one evaluation.
    (diagnostic,) = runner.job_commands(
        "qad-train", "run8", group_size=128, abort_above=0.19, abort_at_step=250,
        sets="output_dir=/mnt/halo/runs/qad_w3_g128_diag; warmup_steps=30;test_size=0.02; model_revision=null",
    )
    assert diagnostic[diagnostic.index("--exploratory-group-size") + 1] == "128"
    assert diagnostic[diagnostic.index("--abort-at-step") + 1] == "250"
    assert diagnostic[diagnostic.index("--abort-if-eval-loss-above") + 1] == "0.19"
    chosen = _sets_of(diagnostic)
    assert chosen["output_dir"] == "/mnt/halo/runs/qad_w3_g128_diag" and chosen["warmup_steps"] == 30
    assert chosen["test_size"] == 0.02 and chosen["model_revision"] is None
    with pytest.raises(ValueError, match="key=value"):
        runner.job_commands("qad-train", "run9", sets="warmup_steps")
    # The ablation grid has its own zero-shot checkpoint, and every command on it names the group size.
    assert runner.job_commands("export-ptq", "r", out="checkpoints/w3_ptq_g128", group_size=128)[0][-2:] == [
        "--group-size", "128",
    ]
    (g128,) = runner.job_commands("compare-codes", "r", model="checkpoints/x", out="c.json", group_size=128)
    assert g128[g128.index("--first") + 1] == "/mnt/halo/checkpoints/w3_ptq_g128"
    assert g128[-2:] == ["--group-size", "128"]
    (exported,) = runner.job_commands(
        "export-ckpt", "r", model="runs/x/checkpoint-1", out="checkpoints/y", group_size=128
    )
    assert exported[-2:] == ["--group-size", "128"]

    # The check before Run A, on the ablation recipe: the v3 epoch-1 weights as a model (not a resume), 8 rows per
    # micro-batch at the training length, the v3 run's held-out rows evaluated before the first step, the limit.
    check, limit = runner.job_commands("vram-batch", "run5")
    assert check[2].endswith("recipes/qad_w3_g128.yaml")
    chosen = _sets_of(check)
    assert chosen["model_name_or_path"] == "/mnt/halo/runs/qad_w3_g128_v3_5.0e-06_b2-0.999/checkpoint-838"
    assert chosen["model_revision"] is None and "resume_from_checkpoint" not in chosen
    assert chosen["dataset"] == ["/mnt/halo/datasets/mix_75_25_v4/check_dataset"] and chosen["test_size"] is None
    assert chosen["per_device_train_batch_size"] == 8 and chosen["gradient_accumulation_steps"] == 1
    assert chosen["max_length"] == 8192 and chosen["eval_on_start"] is True and chosen["max_steps"] == 2
    assert limit[limit.index("--memory-limit-bytes") + 1] == "125000000000"

    recipes = REPO_ROOT / "configs" / "edgethink" / "recipes"
    ablation, _ = common.load_recipe(recipes / "qad_w3_g128.yaml")
    recipe, edge = common.load_recipe(recipes / "qad_w3_g64.yaml")
    assert runner.QAD_RUN_ROOT == "/mnt/halo/runs/qad_w3_g64_v4"
    # The ablation recipe is Run A as it ran: the g=128 v3 epoch-1 weights, 8 rows per micro-batch at 1.5e-5.
    assert ablation["model_name_or_path"] == runner.V3_EPOCH1_RUN + "/checkpoint-838"
    assert ablation["output_dir"] == "/mnt/halo/runs/qad_w3_g128_v4_from838" and ablation["learning_rate"] == 1.5e-05
    assert (ablation["per_device_train_batch_size"], ablation["gradient_accumulation_steps"]) == (8, 1)
    # Run C: the master weights of the g=64 epoch on mix v3 as the model, a fresh schedule, its own directory.
    assert edge["quantizer"]["group_size"] == 64
    assert recipe["model_name_or_path"] == "/mnt/halo/runs/qad_w3_g64_v3_diag/checkpoint-838"
    assert "model_revision" not in recipe and "resume_from_checkpoint" not in recipe
    assert recipe["teacher_model"] == "google/gemma-4-E4B-it" and len(recipe["teacher_model_revision"]) == 40
    assert recipe["output_dir"] == "/mnt/halo/runs/qad_w3_g64_v4_from838" and "test_size" not in recipe
    assert (recipe["per_device_train_batch_size"], recipe["gradient_accumulation_steps"]) == (4, 2)
    # Apart from the grid, the starting weights, the rate and the batching, the two recipes are one recipe.
    differing = {key for key in set(recipe) | set(ablation) if recipe.get(key) != ablation.get(key)}
    assert differing == {
        "model_name_or_path", "output_dir", "learning_rate", "per_device_train_batch_size",
        "gradient_accumulation_steps",
    }
    expected = {
        "learning_rate": 8.0e-06, "adam_beta2": 0.999,
        "lr_scheduler_type": "cosine", "warmup_steps": 50, "max_grad_norm": 1.0,
        "weight_decay": 0.0, "per_device_eval_batch_size": 4,
        "num_train_epochs": 1.0, "max_length": 8192, "gradient_checkpointing": True, "bf16_optimizer": True,
        "distill_loss": "kl_divergence", "distill_topk": 64, "use_chunked_distillation_loss": True,
        "eval_strategy": "steps", "eval_steps": 250, "save_strategy": "steps", "save_steps": 500,
        "save_only_model": False, "save_total_limit": 2,
        "dataset": ["artifacts/training_mix/mix_75_25_v4/dataset"],
    }
    assert {key: recipe[key] for key in expected} == expected


class _StagedTrainer:
    """The part of a Trainer the staged runner touches: arguments, callbacks, a state and save_model."""

    def __init__(self, output_dir, *, max_steps, save_steps, save_strategy="steps", saves=True):
        self.args = types.SimpleNamespace(output_dir=str(output_dir), save_steps=save_steps,
                                          save_strategy=save_strategy)
        self.state = types.SimpleNamespace(global_step=0, max_steps=max_steps, log_history=[])
        self.callbacks, self.saves, self.saved_models = [], saves, []

    def add_callback(self, callback):
        self.callbacks.append(callback)

    losses: dict = {}        # step -> training loss, for the guard
    eval_losses: dict = {}   # step -> held-out loss

    def save_model(self, path):
        Path(path).mkdir(parents=True)
        self.saved_models.append(path)

    def train(self):
        control = types.SimpleNamespace(should_training_stop=False, should_save=False)
        while self.state.global_step < self.state.max_steps and not control.should_training_stop:
            self.state.global_step += 1
            control.should_save = False
            for callback in self.callbacks:
                callback.on_step_end(self.args, self.state, control)
                if self.state.global_step in self.losses:
                    callback.on_log(self.args, self.state, control, logs={"loss": self.losses[self.state.global_step]})
                if self.state.global_step in self.eval_losses:
                    metrics = {"eval_loss": self.eval_losses[self.state.global_step]}
                    callback.on_evaluate(self.args, self.state, control, metrics=metrics)
            if self.saves and (self.state.global_step % self.args.save_steps == 0 or control.should_save):
                Path(self.args.output_dir, f"checkpoint-{self.state.global_step}").mkdir(parents=True)
                for callback in self.callbacks:
                    callback.on_save(self.args, self.state, control)


def test_staged_runner_stops_on_the_checkpoint_and_leaves_final_weights(tmp_path):
    pytest.importorskip("transformers")

    def run(trainer, stop_at_step):
        state: dict = {}
        common.staged_runner(state, stop_at_step)(lambda t, *a, **k: t.train())(trainer, "context")
        return state

    # The pilot: 20 planned steps, stopped right after the checkpoint of step 10. The plan is untouched.
    pilot = _StagedTrainer(tmp_path / "a", max_steps=20, save_steps=5)
    state = run(pilot, 10)
    assert pilot.state.global_step == 10 and pilot.state.max_steps == 20
    assert state["stopped_at_step"] == 10 and state["final_checkpoint"].endswith("checkpoint-10")
    assert "stopped_without_checkpoint" not in state and pilot.saved_models == []

    # A full run whose last step is not a saving step leaves its weights in final-step-<n>.
    full = _StagedTrainer(tmp_path / "b", max_steps=12, save_steps=5)
    state = run(full, None)
    assert full.state.global_step == 12 and state.get("stopped_at_step") is None
    assert state["final_checkpoint"].endswith("final-step-12") and len(full.saved_models) == 1
    exact = _StagedTrainer(tmp_path / "c", max_steps=10, save_steps=5)
    assert run(exact, None)["final_checkpoint"].endswith("checkpoint-10") and exact.saved_models == []

    # A trainer that skips the save does not run on for the rest of the epoch.
    silent = _StagedTrainer(tmp_path / "d", max_steps=20, save_steps=5, saves=False)
    state = run(silent, 10)
    assert silent.state.global_step == 11 and state["stopped_without_checkpoint"] is True

    # A stop step off the save cadence is saved anyway: a resumed trainer keeps its checkpoint's cadence.
    offbeat = _StagedTrainer(tmp_path / "f", max_steps=20, save_steps=4)
    state = run(offbeat, 10)
    assert offbeat.state.global_step == 10 and state["final_checkpoint"].endswith("checkpoint-10")
    assert "stopped_without_checkpoint" not in state

    # The stop step must be a step, and the trainer must save by steps.
    for kwargs, stop in (({"save_steps": 5, "save_strategy": "epoch"}, 10), ({"save_steps": 5}, 0)):
        with pytest.raises(common.RecipeError, match="stop-at-step"):
            run(_StagedTrainer(tmp_path / "e", max_steps=20, **kwargs), stop)


def test_code_comparison_counts_changed_codes_and_scales():
    import compare_w3_codes  # noqa: PLC0415
    from quantization import snap_weight  # noqa: PLC0415

    torch.manual_seed(0)
    first = snap_weight(torch.randn(4, 256), 3, 128, 1e-8).snapped_weight
    same = compare_w3_codes.compare_layer(first, first.clone(), 3, 128)
    assert same["codes"] == 1024 and same["groups"] == 8 and same["codes_changed"] == 0
    assert same["group_scales_changed"] == 0
    # Move the master weights a little and snap again: some codes move one level, few move more.
    moved = snap_weight(first.float() + 0.15 * torch.randn(4, 256), 3, 128, 1e-8).snapped_weight
    counts = compare_w3_codes.compare_layer(first, moved, 3, 128)
    assert 0 < counts["codes_changed"] < 1024
    assert counts["codes_changed"] == counts["codes_changed_by_one_level"] + counts["codes_changed_by_more"]
    assert counts["codes_changed_by_one_level"] > counts["codes_changed_by_more"]


def test_a_run_ends_on_a_loss_that_is_not_finite_or_worse_than_no_training(tmp_path):
    pytest.importorskip("transformers")

    def run(name, *, losses=None, eval_losses=None, abort_above=None):
        trainer = _StagedTrainer(tmp_path / name, max_steps=20, save_steps=50)
        trainer.losses, trainer.eval_losses = losses or {}, eval_losses or {}
        state: dict = {}
        common.staged_runner(state, None, abort_above)(lambda t, *a, **k: t.train())(trainer, "context")
        return trainer, state

    healthy, state = run("ok", losses={5: 0.4}, eval_losses={10: 0.9, 20: 0.5}, abort_above=1.03)
    assert healthy.state.global_step == 20 and "aborted" not in state
    assert state["final_checkpoint"].endswith("final-step-20")
    for name, kwargs, step, reason in (
        ("nan", {"losses": {7: float("nan")}}, 7, "training loss is nan"),
        ("inf", {"eval_losses": {10: float("inf")}}, 10, "held-out loss is inf"),
        ("worse", {"eval_losses": {10: 1.2}, "abort_above": 1.03}, 10, "is above 1.0300"),
    ):
        trainer, state = run(name, **kwargs)
        assert trainer.state.global_step == step and state["aborted"].startswith(f"step {step}: ")
        assert reason in state["aborted"] and state["final_checkpoint"] is None and trainer.saved_models == []
    # Without a threshold a high but finite held-out loss ends nothing.
    assert "aborted" not in run("free", eval_losses={10: 5.0})[1]

    def run_at(name, eval_losses, step):
        trainer = _StagedTrainer(tmp_path / name, max_steps=20, save_steps=50)
        trainer.losses, trainer.eval_losses = {}, eval_losses
        state: dict = {}
        common.staged_runner(state, None, 0.26, step)(lambda t, *a, **k: t.train())(trainer, "context")
        return trainer, state

    # Tied to one step: only that evaluation is held against the threshold.
    assert "aborted" not in run_at("later", {5: 0.2, 10: 0.25, 15: 0.9}, 10)[1]
    trainer, state = run_at("at", {5: 0.2, 10: 0.27}, 10)
    assert trainer.state.global_step == 10 and "is above 0.2600" in state["aborted"]


def test_memory_check_reads_peak_memory_step_time_and_the_limit():
    def record(reserved, losses=(0.9, 0.5), error=None, steps=2):
        return {
            "trainer_class": "T", "optimizer_class": "O", "error": error, "stopped_at_step": 2, "max_steps": 3,
            "device_total_memory": 150_000_000_000,
            "steps": [{"step": i + 1, "seconds": 20.0 if i == 0 else 2.0 + i, "peak_allocated": reserved - 10**9,
                       "peak_reserved": reserved} for i in range(steps)],
            "logs": [{"step": i + 1, "loss": loss, "learning_rate": 1e-5} for i, loss in enumerate(losses)]
            + [{"step": 2, "eval_loss": 0.7}],
        }

    limit = 130 * 10**9
    passed = smoke_compare.memory_check([record(96 * 10**9), record(118 * 10**9, steps=3)], limit)
    assert passed["passed"] and [run["within_limit"] for run in passed["runs"]] == [True, True]
    assert passed["runs"][0]["peak_reserved_bytes"] == 96 * 10**9 and passed["runs"][0]["first_step_seconds"] == 20.0
    assert [run["steady_state_step_seconds"] for run in passed["runs"]] == [3.0, 3.5]
    assert passed["runs"][0]["eval_losses"] == [0.7]
    for bad in (record(131 * 10**9), record(96 * 10**9, losses=(0.9, float("nan"))),
                record(96 * 10**9, error="OutOfMemoryError: CUDA out of memory"), record(96 * 10**9, steps=1)):
        assert smoke_compare.memory_check([record(96 * 10**9), bad], limit)["passed"] is False
    assert smoke_compare.memory_check([], limit)["passed"] is False


def test_vllm_serving_and_request_bodies(monkeypatch):
    runner = _load("modal_train_eval", monkeypatch)
    serve = runner.vllm_serve_command("google/gemma-4-E4B-it", "4ecc2ba6")
    assert serve[:3] == ["vllm", "serve", "google/gemma-4-E4B-it"]              # the image has no bare python
    assert serve[serve.index("--max-model-len") + 1] == "16384"
    assert serve[serve.index("--gpu-memory-utilization") + 1] == "0.85" and serve[-2:] == ["--revision", "4ecc2ba6"]
    assert "--revision" not in runner.vllm_serve_command("/mnt/halo/checkpoints/w3_ptq_g128")

    request = {"id": "a", "prompt": "<bos><|turn>user\nHi<turn|>\n<|turn>model\n", "prompt_tokens": 9,
               "max_tokens": 8192, "seed": 7}
    body = runner.completion_body(request)
    assert body["prompt"] == request["prompt"] and body["add_special_tokens"] is False   # <bos> is in the text already
    assert body["skip_special_tokens"] is False and body["return_token_ids"] is True
    assert (body["temperature"], body["top_p"], body["top_k"], body["seed"]) == (1.0, 0.95, 64, 7)
    assert body["max_tokens"] == 8192
    assert runner.completion_body({**request, "prompt_tokens": 16000})["max_tokens"] == 16384 - 16000 - 8
    assert "logit_bias" not in body
    assert runner.completion_body({**request, "logit_bias": {"10": -2.0}})["logit_bias"] == {"10": -2.0}

    payload = {"choices": [{"text": "Hello.", "finish_reason": "stop", "token_ids": [1, 2]}],
               "usage": {"prompt_tokens": 9, "completion_tokens": 2}}
    record = runner.completion_record(request, payload, 1.234)
    assert record == {
        "id": "a", "text": "Hello.", "num_tokens": 2, "finish_reason": "stop", "truncated": False,
        "token_ids": [1, 2], "prompt_tokens": 9, "prompt_tokens_match": True, "seconds": 1.23,
    }
    cut = {"choices": [{"text": "Hel", "finish_reason": "length"}]}
    cut["usage"] = {"prompt_tokens": 10, "completion_tokens": 1}
    record = runner.completion_record(request, cut, 0.5)
    assert record["truncated"] is True and record["prompt_tokens_match"] is False and record["token_ids"] is None


def test_sanity_check_stops_a_server_that_reads_the_prompt_differently(monkeypatch):
    runner = _load("modal_train_eval", monkeypatch)
    requests = [{"id": "sanity/arithmetic", "prompt_tokens": 25, "expect": "42"}]
    good = [{"id": "sanity/arithmetic", "text": "42", "num_tokens": 2, "prompt_tokens": 25}]
    good[0]["prompt_tokens_match"] = True
    assert runner.sanity_problems(good, requests) == []
    off_by_one = [{**good[0], "prompt_tokens": 26, "prompt_tokens_match": False}]
    assert "does not read the prompt as the tests tokenize it" in runner.sanity_problems(off_by_one, requests)[0]
    assert "is not in the answer" in runner.sanity_problems([{**good[0], "text": "41"}], requests)[0]
    assert "empty completion" in runner.sanity_problems([{**good[0], "text": " ", "num_tokens": 0}], requests)[0]
    failed = [{"id": "sanity/arithmetic", "error": "HTTPError: refused"}]
    assert "refused" in runner.sanity_problems(failed, requests)[0]

    job = runner.generate_job("google/gemma-4-E4B-it", "4ecc2ba6", "generation/r.jsonl", "generation/c.jsonl", [])
    assert job["model"] == "google/gemma-4-E4B-it" and job["revision"] == "4ecc2ba6"
    assert job["requests"] == "/mnt/halo/generation/r.jsonl" and job["out"] == "/mnt/halo/generation/c.jsonl"
    local = runner.generate_job("checkpoints/w3_ptq_g128", "4ecc2ba6", "generation/r.jsonl", "generation/c.jsonl", [])
    assert local["model"] == "/mnt/halo/checkpoints/w3_ptq_g128" and local["revision"] is None


def test_the_client_does_not_start_beside_a_server_that_already_answers(monkeypatch, tmp_path):
    runner = _load("modal_train_eval", monkeypatch)
    started = []
    monkeypatch.setattr(runner, "_healthy", lambda: True)
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *args, **kwargs: started.append(args))
    requests, out = tmp_path / "requests.jsonl", tmp_path / "completions.jsonl"
    requests.write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="a server already answers on port"):
        runner.serve_and_generate({"model": "/tmp/snapped_variant", "requests": str(requests), "out": str(out)})
    assert started == [] and not out.exists()


# ---------------------------------------------------------------------------
# Two-phase generation: requests out, stored completions in
# ---------------------------------------------------------------------------


def test_request_rows_and_stored_completions_round_trip(tokenizer, tmp_path):
    settings = GenerationSettings(max_new_tokens=512, seed=3)
    request = GenerationRequest(id="d1", messages=[{"role": "user", "content": "What is 2+2?"}], thinking=True)
    row = request_row(tokenizer, request, settings, index=5, id_prefix="dev_math::")
    assert row["id"] == "dev_math::d1" and row["seed"] == 3 * 1_000_003 + 5 and row["max_tokens"] == 512
    assert row["prompt"].startswith("<bos><|turn>system\n<|think|>") and row["prompt"].endswith("<|turn>model\n")
    assert row["prompt_tokens"] == len(tokenizer.encode(row["prompt"])) and row["thinking"] is True

    stored = tmp_path / "completions.jsonl"
    stored.write_text(
        json.dumps({"id": "dev_math::d1", "text": "\\boxed{4}", "num_tokens": 5, "truncated": False}) + "\n"
        + json.dumps({"id": "dev_math::d2", "error": "HTTPError: 500"}) + "\n",
        encoding="utf-8",
    )
    backend = StoredBackend(stored).with_prefix("dev_math::")
    assert backend.generate([request], settings) == [
        {"id": "d1", "text": "\\boxed{4}", "num_tokens": 5, "truncated": False}
    ]
    for missing, reason in (("d2", "failed: HTTPError: 500"), ("d3", "is missing")):
        with pytest.raises(KeyError, match=reason):
            backend.generate([GenerationRequest(id=missing, messages=request.messages)], settings)


def test_retention_eval_scores_completions_generated_elsewhere(tokenizer, tmp_path, monkeypatch):
    suites = run_retention_eval.load_suites(run_retention_eval.DEFAULT_SUITES_DIR) if (
        run_retention_eval.DEFAULT_SUITES_DIR / "dev_math.jsonl"
    ).exists() else None
    if suites is None:
        pytest.skip("the frozen retention suites are not built on this machine")
    settings = GenerationSettings(max_new_tokens=2048, seed=0)
    requests_file = tmp_path / "requests.jsonl"
    counts = run_retention_eval.dump_requests(suites, settings, tokenizer, requests_file)
    assert counts == {"ifeval": 160, "mmlu_pro_non_math": 240, "dev_math": 150, "bfcl_tool_use": 160}
    rows = [json.loads(line) for line in requests_file.read_text(encoding="utf-8").splitlines()]
    assert len({row["id"] for row in rows}) == 710 and all("::" in row["id"] for row in rows)

    # Stand in for the engine: the toy backend answers each suite, and its answers are stored under the file's ids.
    toy = ToyBackend(skill=1.0, mean_tokens=64)
    stored = tmp_path / "completions.jsonl"
    with open(stored, "w", encoding="utf-8") as handle:
        for category in run_retention_eval.RETENTION_CATEGORIES:
            requests = run_retention_eval.build_requests(category, suites[category])
            for completion in toy.generate(requests, settings):
                handle.write(json.dumps({**completion, "id": f"{category}::{completion['id']}"}) + "\n")
    out = tmp_path / "scored"
    arguments = ["--completions-from", str(stored), "--out", str(out), "--max-new-tokens", "2048"]
    assert run_retention_eval.main(arguments) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["backend"] == "vllm-offline" and summary["math_grader_backend"] == "sympy"
    assert summary["reports"]["dev_math"]["accuracy"] == 1.0
    assert summary["reports"]["mmlu_pro_non_math"]["accuracy"] == 1.0
    assert summary["num_items"] == counts


def test_math_requests_rows_and_rollout_groups(tokenizer):
    problems = [{"prompt": f"What is {n}+{n}?", "answer": str(2 * n), "source_index": 100 + n} for n in range(1, 5)]
    requests = offline_generation.math_requests(problems, tokenizer, split="train_math", samples=4, seed=1)
    assert len(requests) == 16 and len({request["id"] for request in requests}) == 16
    assert len({request["seed"] for request in requests}) == 16                # every sample has its own seed
    first = requests[0]
    assert first["id"] == "train_math/101/s0" and first["group"] == "train_math/101"
    assert first["messages"] == [{"role": "user", "content": "What is 1+1?\n\nPut your final answer in \\boxed{}."}]
    assert first["prompt"].endswith("<|turn>model\n") and "<|think|>" in first["prompt"]

    def completion(request, answer, truncated=False):
        text = f"<|channel>thought\nAdding.<channel|>The sum is \\boxed{{{answer}}}."
        ids = tokenizer.encode(text)
        return {"id": request["id"], "text": text, "num_tokens": len(ids), "truncated": truncated, "token_ids": ids}

    completions = [completion(request, request["answer"]) for request in requests[:4]]
    completions += [completion(requests[4], "999"), completion(requests[5], requests[5]["answer"], truncated=True)]
    completions += [{"id": requests[6]["id"], "error": "HTTPError: 500"}]
    rows, stats = offline_generation.math_rows(requests[:8], completions, tokenizer)
    assert stats["rows"] == 5 and stats["left_out"] == {"hit_token_limit": 1, "request_failed": 1, "no_completion": 1}
    assert stats["teacher_accuracy_on_kept_rows"] == 0.8                       # the wrong answer is kept, and counted
    assert stats["rows_rendering_back_to_sampled_tokens"] == 5 == stats["rows_compared_with_engine_token_ids"]
    row = rows[0]
    answer = {"role": "assistant", "content": "The sum is \\boxed{2}.", "reasoning_content": "Adding."}
    assert row["messages"][-1] == answer
    assert row["thinking"] is True and row["source"].startswith("teacher:google/gemma-4-E4B-it@")
    assert row["meta"]["teacher_correct"] is True and row["meta"]["renders_back_to_sampled_tokens"] is True

    groups = offline_generation.rollout_groups(requests, [completion(r, r["answer"]) for r in requests[:12]])
    assert [group["id"] for group in groups] == ["train_math/101", "train_math/102", "train_math/103"]
    assert all(len(group["completions"]) == 4 and group["messages"][0]["role"] == "user" for group in groups)
    with pytest.raises(SystemExit, match="sealed benchmark"):
        offline_generation.refuse_sealed(Path("reference/datasets/math500/test.jsonl"))
    assert len(offline_generation.sanity_requests(tokenizer)) == 2


# ---------------------------------------------------------------------------
# Launcher pieces: --set, the smoke recorder, the resume comparison, the export check
# ---------------------------------------------------------------------------


def test_halo_is_handed_the_chat_template_with_lf_line_endings(tmp_path, monkeypatch):
    yaml = pytest.importorskip("yaml")
    checkout = tmp_path / "checkout"
    (checkout / "configs").mkdir(parents=True)
    crlf = b"{{- '<|turn>model' }}\r\n{{ messages }}\r\n"                      # as core.autocrlf leaves it
    (checkout / "configs" / "t.jinja").write_bytes(crlf)
    monkeypatch.setattr(common, "REPO_ROOT", checkout)
    path = common.write_halo_config({"chat_template": "configs/t.jinja", "max_steps": 2}, tmp_path / "out")
    written = yaml.safe_load(path.read_text(encoding="utf-8"))
    copy = Path(written["chat_template"])
    assert copy.parent == path.parent and copy.read_bytes() == b"{{- '<|turn>model' }}\n{{ messages }}\n"
    assert written["max_steps"] == 2
    with pytest.raises(common.RecipeError, match="is not a file"):
        common.write_halo_config({"chat_template": "configs/missing.jinja"}, tmp_path / "out2")
    # A template given as text, and a recipe without one, pass through untouched.
    inline = common.write_halo_config({"chat_template": "{{ messages }}"}, tmp_path / "out3")
    assert yaml.safe_load(inline.read_text(encoding="utf-8")) == {"chat_template": "{{ messages }}"}
    plain = common.write_halo_config({"max_steps": 1}, tmp_path / "out4")
    assert yaml.safe_load(plain.read_text(encoding="utf-8")) == {"max_steps": 1}


def test_apply_sets_reads_values_as_yaml_and_protects_the_edgethink_block():
    halo = {"max_steps": 100, "dataset": ["a.jsonl"]}
    common.apply_sets(halo, ["max_steps=2", 'dataset=["/mnt/x.jsonl"]', "save_only_model=false", 'eval_strategy="no"'])
    assert halo == {"max_steps": 2, "dataset": ["/mnt/x.jsonl"], "save_only_model": False, "eval_strategy": "no"}
    for bad in ("max_steps", "=3", "edgethink={}"):
        with pytest.raises(common.RecipeError):
            common.apply_sets(dict(halo), [bad])


class _FakeTrainer:
    def __init__(self, model, teacher=None):
        self.model, self.teacher_model, self.callbacks = model, teacher, []
        self.state = types.SimpleNamespace(global_step=0)
        self.optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.0)

    def add_callback(self, callback):
        self.callbacks.append(callback)


def _wrapped_toy():
    import gate12_probe as probe  # noqa: PLC0415

    pm = probe.build_toy_probe_model(0)
    manifest = probe.wrap_to_w3(pm)
    return pm.model, manifest, probe


def test_smoke_recorder_measures_a_run_and_writes_it_even_when_the_run_fails(tmp_path):
    model, manifest, probe = _wrapped_toy()
    teacher = probe.build_toy_probe_model(1).model.requires_grad_(False)
    trainer = _FakeTrainer(model, teacher)
    state = {"manifest": manifest}

    def run_trainer(trainer, fail=False):
        (callback,) = trainer.callbacks
        callback.on_train_begin(None, trainer.state, None)
        for step in range(2):
            callback.on_step_begin(None, trainer.state, None)
            for layer in probe.wrapped_layers(trainer.model).values():
                layer.weight.grad = torch.full_like(layer.weight, 0.5)
            callback.on_pre_optimizer_step(None, trainer.state, None, model=trainer.model)
            trainer.state.global_step += 1
            callback.on_step_end(None, trainer.state, None)
            callback.on_log(None, trainer.state, None, logs={"loss": 1.0 / (step + 1)})
        if fail:
            raise RuntimeError("out of memory at step 3")
        return "trained"

    path = tmp_path / "smoke" / "run.json"
    assert common.smoke_recorder(path, state)(run_trainer)(trainer) == "trained"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["trainer_class"] == "_FakeTrainer" and record["optimizer_class"].endswith("SGD")
    assert record["global_step"] == 2 and [step["step"] for step in record["steps"]] == [1, 2]
    assert record["gradients"] == [
        {"step": 1, "wrapped": 24, "with_gradient": 24, "finite": 24, "nonzero": 24},
        {"step": 2, "wrapped": 24, "with_gradient": 24, "finite": 24, "nonzero": 24},
    ]
    assert record["student"]["wrapped_linears"] == 24 == record["manifest_wrapped"]
    assert record["teacher"]["wrapped_linears"] == 0 and record["teacher"]["trainable_parameters"] == 0
    assert [entry["loss"] for entry in record["logs"]] == [1.0, 0.5] and record["error"] is None
    assert state["smoke"]["global_step"] == 2

    failing = _FakeTrainer(model)
    with pytest.raises(RuntimeError, match="out of memory"):
        common.smoke_recorder(tmp_path / "failed.json", {})(lambda trainer: run_trainer(trainer, fail=True))(failing)
    failed = json.loads((tmp_path / "failed.json").read_text(encoding="utf-8"))
    assert failed["error"] == "RuntimeError: out of memory at step 3" and failed["teacher"] is None


def test_resume_comparison_tells_exact_from_clean_from_broken():
    logs = [{"step": 1, "loss": 0.9}, {"step": 2, "loss": 0.7}, {"step": 2, "train_runtime": 3.0, "train_loss": 0.8}]
    first = {"logs": logs, "optimizer_class": "halo.optimizers.adamw_bf16.AdamWBF16", "global_step": 2}
    resumed = {"logs": [{"step": 2, "loss": 0.7}], "steps": [{"step": 2}], "global_step": 2, "error": None,
               "optimizer_class": "halo.optimizers.adamw_bf16.AdamWBF16"}
    weights = {"model.safetensors": "a" * 64}
    exact = smoke_compare.compare(first, resumed, weights, dict(weights))
    assert exact["resume_exact"] and exact["resume_clean"] and exact["loss_abs_difference"] == {"loss": 0.0}
    assert exact["resumed_steps_taken"] == [2] and exact["first_run_losses"] == {"loss": 0.7}
    other_noise = smoke_compare.compare(first, resumed, weights, {"model.safetensors": "b" * 64})
    assert other_noise["resume_clean"] and not other_noise["resume_exact"] and other_noise["losses_identical"]
    drifted = smoke_compare.compare(first, {**resumed, "logs": [{"step": 2, "loss": 0.75}]}, weights, dict(weights))
    assert not drifted["resume_exact"] and drifted["loss_abs_difference"]["loss"] == pytest.approx(0.05)
    broken = smoke_compare.compare(first, {**resumed, "global_step": 1, "logs": []}, weights, dict(weights))
    assert not broken["resume_clean"] and not broken["resume_exact"]


def test_export_snaps_every_wrapped_layer_onto_its_grid():
    import export_w3_ptq  # noqa: PLC0415

    model, manifest, probe = _wrapped_toy()
    names_before = sorted(model.state_dict())
    result = export_w3_ptq.snap_wrapped_layers(model)
    assert result == {"wrapped": 24, "changed_by_snapping": 24, "exactly_on_grid": 24, "snaps_to_itself_again": 24}
    for layer in probe.wrapped_layers(model).values():
        groups = layer.weight.reshape(layer.weight.shape[0], -1, layer.group_size)
        assert max(len(torch.unique(group)) for row in groups for group in row[:2]) <= 7
    assert sorted(model.state_dict()) == names_before                         # an engine finds the names it expects
    assert export_w3_ptq.snap_wrapped_layers(model)["changed_by_snapping"] == 0   # snapping again changes nothing


def test_recipe_checker_knows_which_halo_script_parses_which_recipe():
    import check_recipes  # noqa: PLC0415

    assert check_recipes.halo_script_for({"stage": "qad"}).endswith("distillation/teacher_distill.py")
    assert check_recipes.halo_script_for({"stage": "grpo", "path": "a"}).endswith("grpo/online.py")
    assert check_recipes.halo_script_for({"stage": "grpo", "path": "b"}).endswith("grpo/offline.py")
    with pytest.raises(ValueError):
        check_recipes.halo_script_for({"stage": "eval"})
    recipes = sorted(path.name for path in check_recipes.RECIPES_DIR.glob("*.yaml"))
    assert recipes == [
        "affine_sft_23_centered.yaml", "affine_sft_23_cpdi.yaml", "affine_sft_23_orig.yaml",
        "grpo_path_a_control.yaml", "grpo_path_a_flagship.yaml", "grpo_path_b_b1_step600.yaml",
        "grpo_path_b_b1_step600_pilot18b.yaml", "grpo_path_b_offline.yaml", "opd_w3_g32_pilot_a974.yaml",
        "qad_w3_affine_21b2.yaml", "qad_w3_g128.yaml", "qad_w3_g32_control_pilot_a974.yaml", "qad_w3_g64.yaml",
        "sft_b1_21a_random_correct.yaml", "sft_b1_21a_shortest_natural.yaml",
        "sft_b1_step600_smoke.yaml", "smpo_arm_b_21d.yaml", "smpo_b1_step600_smoke.yaml",
    ]


def test_prompt20_jobs_run_their_scripts_on_the_right_hardware(monkeypatch):
    runner = _load("modal_train_eval", monkeypatch)
    (check,) = runner.job_commands("sft-check", "r")
    assert check[1].endswith("sft_smpo_smoke.py") and check[2] == "check-datasets"
    assert [path.split("/")[-2] for path in check[check.index("--datasets") + 1:check.index("--out")]] == [
        "random_correct_sft", "shortest_natural_sft",
    ]
    (smoke,) = runner.job_commands("sft-smoke", "r")
    assert smoke[2] == "run" and smoke[smoke.index("--data") + 1] == "/mnt/halo/diagnostics_20a/smoke_data.jsonl"
    (prep,) = runner.job_commands("rep-prep", "r")
    assert prep[1].endswith("w3_rep_screen.py") and prep[2] == "prep"
    assert {"sft-check", "rep-prep"} <= set(runner.CPU_JOBS) and "sft-smoke" not in runner.CPU_JOBS
