"""Prompt 19: a distillation run started fresh from a checkpoint of an exploratory run, the snap digest of an
existing export, the student-trace audit and the two matched mixes, and the jobs that run them."""

from __future__ import annotations

import collections
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "edgethink"))
sys.path.insert(0, str(REPO))

import launcher_common as common  # noqa: E402
import modal_train_eval as launcher  # noqa: E402
import opd_traces  # noqa: E402
import train_qad as qad  # noqa: E402
from quantization import fixed_clip  # noqa: E402
from quantization.ste import STEQuantizedLinear  # noqa: E402

RECIPES = REPO / "configs" / "edgethink" / "recipes"
THOUGHT = "<|channel>thought\nwork<channel|>"


def _cases():
    path = Path(__file__).with_name("test_fixed_clip.py")
    spec_file = importlib.util.spec_from_file_location("fixed_clip_cases", path)
    cases = importlib.util.module_from_spec(spec_file)
    spec_file.loader.exec_module(cases)
    return cases


def _pilot(tmp_path, cases):
    """A toy pilot run under an exploratory quantizer, and the pinned start checkpoint it leaves."""
    reference = cases._calibrate(tmp_path, "w4_attn_down_act")
    spec = fixed_clip.load_exploratory_quantizer(reference["config_path"])
    quantizer = {**common.QUANTIZER, "expected_wrapped_linears": 7 * cases.LAYERS}
    quantizer["allowed_target_prefixes"] = ["layers"]
    trained = tmp_path / "pilot"
    state: dict = {}
    common.exploratory_loader(common.wrapping_loader(lambda: (cases._stock(), None), quantizer, state), spec, state,
                              (trained, {"stage": "qad"}))()  # fmt: skip
    checkpoint = trained / "pinned" / "checkpoint-974"
    checkpoint.mkdir(parents=True)
    (checkpoint / common.QUANTIZER_SIDECAR).write_bytes((trained / common.QUANTIZER_SIDECAR).read_bytes())
    return spec, quantizer, state["model"], checkpoint


def test_the_stored_snap_digest_of_an_export_is_the_digest_taken_when_it_was_exported(tmp_path):
    cases = _cases()
    _, _, model, _ = _pilot(tmp_path, cases)
    at_export = fixed_clip.wrapped_snap_sha256(model)                 # what the export records, from the masters
    paths = [name for name, module in model.named_modules() if isinstance(module, STEQuantizedLinear)]
    with torch.no_grad():
        for name in paths:
            layer = model.get_submodule(name)
            layer.weight.copy_(layer.snap_to_grid().snapped_weight.to(layer.weight.dtype))
    export = tmp_path / "export"
    export.mkdir()
    tensors = {key: value.detach().clone().contiguous() for key, value in model.state_dict().items()}
    save_file(tensors, str(export / "model.safetensors"))
    assert fixed_clip.stored_snap_sha256(export, paths) == at_export
    moved = dict(tensors)
    moved[f"{paths[0]}.weight"] = moved[f"{paths[0]}.weight"] + 1
    save_file(moved, str(export / "model.safetensors"))
    assert fixed_clip.stored_snap_sha256(export, paths) != at_export
    with pytest.raises(ValueError, match="in no weight file"):
        fixed_clip.stored_snap_sha256(export, [*paths, "layers.99.q_proj"])


def test_distillation_starts_fresh_from_a_pilot_checkpoint_on_its_snap_only(tmp_path):
    cases = _cases()
    spec, quantizer, model, checkpoint = _pilot(tmp_path, cases)
    with torch.no_grad():                                               # the pilot trained: its masters moved
        for module in model.modules():
            if isinstance(module, STEQuantizedLinear):
                module.weight.mul_(1.05)
    start_digest = fixed_clip.wrapped_snap_sha256(model)
    policy_load = collections.namedtuple("PolicyLoad", ["model", "processing_class", "tokenizer", "is_vlm"])

    def run(weights, out):
        """Halo's loader stand-in returns ``weights()``, as Halo loads model_name_or_path."""
        module = types.ModuleType("fake_teacher_distill_script")
        module.load_policy_model = lambda *a, **k: policy_load(weights(), "proc", "tok", False)
        module.run_trainer = lambda trainer, context, **k: None
        module.main = lambda: module.load_policy_model("context", "config")
        plan = {"mode": "halo_trainer", "quantizer": quantizer, "output_dir": str(out), "exploratory_quantizer": spec,
                "start_checkpoint": str(checkpoint), "start_snap_sha256": start_digest, "exploratory": spec["name"]}
        return qad.run_halo_trainer({}, plan, [], module=module, enable_attn=lambda: {"changed": False})

    with pytest.raises(ValueError, match="a run starts only from the weights"):    # stock weights, not the pilot's
        run(cases._stock, tmp_path / "from_stock")
    state = run(lambda: _unwrapped_copy(model, cases), tmp_path / "opd")
    assert state["start_snap_check"] == "equal to the start checkpoint's snap"
    sidecar = json.loads((tmp_path / "opd" / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))
    assert sidecar[common.START_SNAP_KEY] == start_digest and sidecar["start_checkpoint"] == str(checkpoint)
    assert sidecar[common.STEP0_SNAP_KEY] == spec["reference_snapped_decoder_linear_sha256"]
    assert sidecar["stage"] == "qad"


def _unwrapped_copy(model, cases):
    """A plain toy model holding ``model``'s master weights, as a checkpoint of it loads."""
    fresh = cases._stock()
    state = {key.replace(".weight_master", ".weight"): value for key, value in model.state_dict().items()}
    fresh.load_state_dict({key: state[key] for key in fresh.state_dict()}, strict=True)
    return fresh


def test_the_recipes_differ_in_dataset_and_output_dir_only_and_start_from_pilot_a_974(capsys):
    opd, edge_opd = common.load_recipe(RECIPES / "opd_w3_g32_pilot_a974.yaml")
    control, edge_control = common.load_recipe(RECIPES / "qad_w3_g32_control_pilot_a974.yaml")
    assert edge_opd == edge_control
    assert sorted(key for key in set(opd) | set(control) if opd.get(key) != control.get(key)) == [
        "dataset", "output_dir",
    ]
    expected = {
        "per_device_train_batch_size": 4, "gradient_accumulation_steps": 2, "max_steps": 500, "learning_rate": 4.0e-06,
        "lr_scheduler_type": "cosine", "warmup_steps": 25, "adam_beta2": 0.999, "max_grad_norm": 1.0,
        "bf16_optimizer": True, "max_length": 8192, "eval_steps": 100, "save_steps": 250, "distill_topk": 64,
        "distill_loss": "kl_divergence", "use_chunked_distillation_loss": True,
        "teacher_model_revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    }
    assert {key: opd[key] for key in expected} == expected
    assert edge_opd["start_snap_sha256"] == "81a245f076726e850b294b30e5730a95f6caf397933a8e3f84e58694c2b1d162"
    start = "/mnt/halo/runs/pilot_a_w3_g32_act/pinned/checkpoint-974"
    assert opd["model_name_or_path"] == edge_opd["start_checkpoint"] == start
    plan = qad.validate_qad_recipe(opd, edge_opd, "halo_trainer")
    assert plan["start_checkpoint"] and plan["exploratory"] == "pilot_a_w3_g32_act"
    recipe = str(RECIPES / "opd_w3_g32_pilot_a974.yaml")
    assert qad.main([recipe, "--dry-run-config"]) == 0
    assert qad.main([recipe, "--dry-run-config", "--exploratory-quantizer",
                     "configs/edgethink/exploratory/pilot_a_w3_g32_act.json"]) == 2  # fmt: skip
    assert "takes no --exploratory-* option" in capsys.readouterr().out
    with pytest.raises(common.RecipeError, match="halo_trainer mode only"):
        qad.validate_qad_recipe(opd, edge_opd, "cached_teacher")
    for stock in (RECIPES / "qad_w3_g64.yaml", RECIPES / "qad_w3_g128.yaml"):        # the existing recipes unchanged
        halo, edge = common.load_recipe(stock)
        assert "start_checkpoint" not in qad.validate_qad_recipe(halo, edge, "halo_trainer")


def test_the_jobs_run_each_recipe_as_written():
    for label, recipe in launcher.OPD_RECIPES.items():
        (command,) = launcher.job_commands("qad-recipe", "r", recipe=recipe, abort_above=0.2)
        assert command[2].endswith(Path(recipe).name) and "--set" not in command
        assert command[command.index("--abort-if-eval-loss-above") + 1] == "0.2"
    (resumed,) = launcher.job_commands("qad-recipe", "r", recipe=launcher.OPD_RECIPES["opd"],
                                       resume="runs/opd_w3_g32_pilot_a974/checkpoint-250")  # fmt: skip
    assert resumed.count("--set") == 1 and "checkpoint-250" in resumed[resumed.index("--set") + 1]
    (digest,) = launcher.job_commands("snap-digest", "r", model="checkpoints/pilot_a_w3_g32_act_step974")
    assert digest[-3:] == ["--out", "/mnt/halo/checkpoints/pilot_a_w3_g32_act_step974", "--measure-only"]
    assert "snap-digest" in launcher.CPU_JOBS and "qad-recipe" not in launcher.CPU_JOBS


# --- the student traces and the mixes ----------------------------------------------------------------------------


def test_problems_keep_each_verdicts_pool_share():
    pool = [{"group": f"train_math/{i}", "teacher": ("incorrect" if i % 3 == 0 else "correct")} for i in range(300)]
    chosen = opd_traces.stratified_problems(pool, 30, seed=1)
    assert len(chosen) == 30 and sum(p["teacher"] == "incorrect" for p in chosen) == 10
    assert chosen == sorted(chosen, key=lambda p: p["group"]) == opd_traces.stratified_problems(pool[::-1], 30, seed=1)
    assert chosen != opd_traces.stratified_problems(pool, 30, seed=2)


def test_the_audit_drops_cut_empty_and_unrenderable_traces(monkeypatch):
    requests = [{"id": f"p{i}/g0", "group": f"p{i}", "teacher": "correct", "answer": "5",
                 "messages": [{"role": "user", "content": "q"}]} for i in range(5)]  # fmt: skip
    completions = [
        {"id": "p0/g0", "text": THOUGHT + "So \\boxed{5}.", "num_tokens": 10, "truncated": False, "token_ids": [1]},
        {"id": "p1/g0", "text": THOUGHT + "So \\boxed{4}.", "num_tokens": 10, "truncated": False, "token_ids": [2]},
        {"id": "p2/g0", "text": "<|channel>thought\nnever closed", "num_tokens": 8192, "truncated": True},
        {"id": "p3/g0", "text": "   ", "num_tokens": 1, "truncated": False},
        {"id": "p4/g0", "text": THOUGHT + "So \\boxed{5}.", "num_tokens": 10, "truncated": False, "token_ids": [3]},
    ]
    monkeypatch.setattr(opd_traces, "generated_roundtrips", lambda *a, sampled_ids=None, **k: sampled_ids != [3])
    traces = opd_traces.grade_traces(requests, completions, tokenizer=None, template="t")
    assert [t["dropped"] for t in traces] == [
        None, None, "hit the token limit (an open thought)", "empty turn", "does not render back to the sampled tokens"
    ]
    assert [t["correct"] for t in traces[:2]] == [True, False] and traces[0]["messages"][-1]["role"] == "assistant"


def test_the_draw_halves_passed_and_failed_and_keeps_the_teacher_failed_share():
    kept = [{"id": f"t{i}", "group": f"g{i}", "correct": i % 2 == 0, "num_tokens": 100,
             "teacher": "incorrect" if i % 5 < 2 else "correct"} for i in range(400)]  # fmt: skip
    drawn = opd_traces.stratified_draw(kept, token_target=10_000, seed=3)
    assert sum(t["num_tokens"] for t in drawn) >= 10_000 and len(drawn) == 100
    passed = [t for t in drawn if t["correct"]]
    assert len(passed) == 50
    for half in (passed, [t for t in drawn if not t["correct"]]):
        assert sum(t["teacher"] == "incorrect" for t in half) == 20                  # 40% of the kept traces
    with pytest.raises(ValueError, match="under the target"):
        opd_traces.stratified_draw(kept, token_target=10**9)


def _stored(i, category, thinking=True):
    messages = ([{"role": "system", "content": "__EDGETHINK_NO_THINK__"}] if not thinking else []) + [
        {"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    return {"id": f"{category}/{i}/{'on' if thinking else 'off'}", "category": category, "source": "teacher",
            "messages": json.dumps(messages), "tools": None}


def test_the_mixes_share_their_general_rows_and_match_math_tokens(tmp_path):
    source = tmp_path / "mix"
    rows = [_stored(i, "math") for i in range(40)]
    rows += [_stored(i, "general_qa", i % 2 == 0) for i in range(200)]
    rows += [_stored(i, "tool_calling") for i in range(100)]
    stats = [{"id": r["id"], "category": r["category"], "supervised_tokens": 100 if r["category"] == "math" else 10}
             for r in rows]  # fmt: skip
    for name, items in (("mix.jsonl", rows), ("row_stats.jsonl", stats), ("heldout.jsonl", rows[:3])):
        opd_traces.write_jsonl(source / name, items)
    traces = [{"id": f"p{i}/g0", "num_tokens": 150, "messages": [{"role": "user", "content": "q"},
                                                                  {"role": "assistant", "content": "x"}]}
              for i in range(10)]  # fmt: skip
    opd_traces.write_jsonl(tmp_path / "kept.jsonl", traces)
    report = opd_traces.build_mixes(tmp_path / "kept.jsonl", tmp_path / "out", source=source, seed=4)
    opd, control = (report["arms"][name] for name in ("opd_w3_g32_mix", "qad_w3_g32_control_mix"))
    assert opd["exposure"]["blocks"]["math"]["supervised_tokens"] == 1500
    assert control["exposure"]["blocks"]["math"]["supervised_tokens"] == 1500             # 15 teacher rows of 100
    assert opd["exposure"]["blocks"]["general"] == control["exposure"]["blocks"]["general"]
    general = opd["exposure"]["blocks"]["general"]["supervised_tokens"]
    assert abs(general / (general + 1500) - (1 - opd_traces.MATH_SHARE)) < 0.01
    assert opd["general_tokens_by_cell"]["general_qa/on"] == opd["general_tokens_by_cell"]["general_qa/off"]
    import datasets  # noqa: PLC0415

    written = {name: datasets.load_from_disk(str(tmp_path / "out" / name / "dataset")) for name in report["arms"]}
    general_ids = {row["id"] for row in written["opd_w3_g32_mix"]["train"] if row["category"] != "math"}
    control_rows = written["qad_w3_g32_control_mix"]["train"]
    assert general_ids == {row["id"] for row in control_rows if row["category"] != "math"}
    assert [row["id"] for row in written["opd_w3_g32_mix"]["test"]] == [row["id"] for row in rows[:3]]
    student = [row for row in written["opd_w3_g32_mix"]["train"] if row["category"] == "math"]
    assert len(student) == 10 and all(row["id"].startswith("opd_w3/") for row in student)
    assert yaml.safe_load(json.dumps(report))["test_rows"] == 3
