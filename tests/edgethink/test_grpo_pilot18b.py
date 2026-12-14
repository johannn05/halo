"""Prompt 18b: the pilot slice, the behavioral probe and gate, the per-step telemetry, and the Halo semantics the
stabilized recipe relies on (the min_log_prob ramp and the negative-row clamp), read from Halo's own source."""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "edgethink"))
sys.path.insert(0, str(REPO))

import grpo_pilot  # noqa: E402
import grpo_telemetry  # noqa: E402
import modal_train_eval as launcher  # noqa: E402
import train_grpo  # noqa: E402

PILOT_RECIPE = REPO / "configs" / "edgethink" / "recipes" / "grpo_path_b_b1_step600_pilot18b.yaml"
COLLAPSED = (
    "Final answer $241/2 \\textrm {a / }$ $\\approx\\dots\\frac{ a e / 1 1 e } $\\mu \\frac 68587 e e}3 \\cdot200 "
    "(e \\cdot a $\\frac $95/9 683})$. $\\frac {\\textbf{a}} e - = 0 .9 - .246$.\n\n81/16 -190/67 - 2 /1366$\\div "
    "$$\\mathbf \\quad } $. \\mathbf $\\approx $\\mathbf $\\cdot $ $(48 . ) $\\dots 2.$ \\# $6\\ldots \\quad $ "
    "$\\cdot \\text $\\frac \\leftarrow \\cdots (1\\cdot 08) \\to (\\mbox}13. 42) + = $ The solution is **$0 \\mathbf "
    "$\\textbf $\\mid2 . $\\mathbf 90\\frac {1 1 8 /} \\underline{}$ - $\\mathrm{7 \\ \\quad}68.8 $\\leftarrow $."
)
HEALTHY = (
    "Week 1: Bill receives $M_0$.\n$A_1 = M_0$. Week 2: Bill adds $\\$2$.\n$A_2 = M_0 + 2$.\n"
    "Total: $1.98 + $5.04 + $9.89$\n    $1.98 + 5.04 = 7.02$\n    $7.02 + 9.89 = 16.91$\n"
    "So $\\frac{1}{2} + \\sqrt{3}$, hence the answer is $\\boxed{16.91}$."
)


def _write_lines(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    return path


def _source(*parts) -> str:
    return (REPO / "halo" / Path(*parts)).read_text(encoding="utf-8")


# --- the slice ---------------------------------------------------------------------------------------------------


def test_pilot_ids_are_a_seeded_sample_of_the_sorted_ids():
    ids = [f"train_math/{i}" for i in range(50)]
    first = grpo_pilot.pilot_group_ids(list(reversed(ids)), 10, seed=7)
    assert first == grpo_pilot.pilot_group_ids(ids, 10, seed=7) == sorted(first)    # the input order does not matter
    assert first != grpo_pilot.pilot_group_ids(ids, 10, seed=8)
    with pytest.raises(ValueError, match="repeat"):
        grpo_pilot.pilot_group_ids(ids + ids[:1], 10)
    with pytest.raises(ValueError, match="asked of"):
        grpo_pilot.pilot_group_ids(ids, 51)


def test_the_slice_copies_its_lines_unchanged_and_refuses_a_dev_math_problem(tmp_path):
    def prompt(text):
        return f"<bos><|turn>user\n{text}\n\nPut your final answer in \\boxed{{}}.<turn|>\n<|turn>model\n"

    groups = [{"id": f"train_math/{i}", "prompt": prompt(f"problem {i}")} for i in range(12)]
    grades = [{"id": f"train_math/{i}/g{k}", "group": f"train_math/{i}", "teacher": "correct",
               "valid_format": k % 2 == 0, "correct_strict": k == 0} for i in range(12) for k in range(8)]  # fmt: skip
    source = tmp_path / "source"
    _write_lines(source / "groups.jsonl", groups)
    _write_lines(source / "grades.jsonl", grades)
    dev = _write_lines(tmp_path / "requests.jsonl", [{"id": "dev_math::dev_math-1", "prompt": prompt("unrelated")}])
    manifest = grpo_pilot.build_slice(source, tmp_path / "out", count=5, seed=3, retention_requests=dev)
    kept = (tmp_path / "out" / "groups.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    source_lines = (source / "groups.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    assert len(kept) == 5 and kept == [line for line in source_lines if line in kept]      # source order, verbatim
    assert manifest["rollouts"] == 40 and manifest["valid_format"] == 0.5 and manifest["pass_at_1_strict"] == 0.125
    picked = {json.loads(line)["id"] for line in kept}
    _write_lines(dev, [{"id": "dev_math::dev_math-1", "prompt": prompt(f"problem {sorted(picked)[0][11:]}")}])
    with pytest.raises(ValueError, match="share a dev_math problem"):
        grpo_pilot.build_slice(source, tmp_path / "again", count=5, seed=3, retention_requests=dev)


# --- the probe and the gate --------------------------------------------------------------------------------------


def test_probe_rows_are_frozen_request_rows_chosen_by_hash():
    suites = {
        "dev_math": [{"id": f"dev_math-{i}"} for i in range(40)],
        "mmlu_pro_non_math": [{"id": f"mmlu-{i}", "category": ("physics" if i % 3 else "law")} for i in range(40)],
    }
    requests = [{"id": f"dev_math::dev_math-{i}", "seed": i} for i in range(40)]
    requests += [{"id": f"mmlu_pro_non_math::mmlu-{i}", "seed": i} for i in range(40)]
    rows = grpo_pilot.probe_requests(requests, suites, seed=5)
    assert len(rows) == 24 and rows == [row for row in requests if row in rows]          # unchanged, in file order
    stem = [row for row in rows if row["id"].startswith("mmlu")]
    assert len(stem) == 8 and all(int(row["id"].rsplit("-", 1)[1]) % 3 for row in stem)  # STEM subjects only
    assert grpo_pilot.probe_ids(["a", "b", "c"], 2, seed=1) == grpo_pilot.probe_ids(["c", "b", "a"], 2, seed=1)
    with pytest.raises(ValueError, match="probe rows found"):
        grpo_pilot.probe_requests(requests[:30], suites, seed=5)


def test_symbol_collapse_is_told_from_math_with_currency_and_escaped_dollars():
    assert grpo_pilot.collapse_hits(COLLAPSED) >= grpo_pilot.COLLAPSE_MIN_HITS and grpo_pilot.is_collapsed(COLLAPSED)
    assert grpo_pilot.collapse_hits(HEALTHY) == 0 and not grpo_pilot.is_collapsed(HEALTHY)
    spread = (" filler words " * 120).join(["$. $"] * 4)                 # four marks, but never four in 1,000 chars
    assert not grpo_pilot.is_collapsed(spread)
    assert grpo_pilot.opens_thought_twice(grpo_pilot.THOUGHT_OPEN * 2 + "x")
    assert not grpo_pilot.opens_thought_twice(grpo_pilot.THOUGHT_OPEN + "x")


def _steps(count, positive_logps=-0.21, positive_kl=0.01, first=1):
    return [{"step": first + i, "loss": 0.1, "positive/logps_mean": positive_logps, "positive/kl_mean": positive_kl}
            for i in range(count)]  # fmt: skip


def _probe(boxed, broken=0):
    return {"categories": {"dev_math": {"valid_format_rate": boxed}}, "broken_completions": broken}


def test_each_gate_criterion_stops_the_arm_on_its_own():
    reference = _probe(0.6875)
    clear = grpo_pilot.evaluate_gate(_steps(50), 50, 0.08, _probe(0.625), reference)
    assert not clear["stop"] and clear["window"] == [31, 50]
    cases = {
        "positive_logps_window_mean": (_steps(30) + _steps(20, positive_logps=-0.26, first=31), 0.08, _probe(0.625)),
        "positive_kl_window_mean": (_steps(30) + _steps(20, positive_kl=0.06, first=31), 0.08, _probe(0.625)),
        "teacher_kl_snapped": (_steps(50), 0.11, _probe(0.625)),
        "boxed_format_drop": (_steps(50), 0.08, _probe(0.4875)),
        "broken_completions": (_steps(50), 0.08, _probe(0.625, broken=2)),
    }
    for name, (steps, kl, probe) in cases.items():
        gate = grpo_pilot.evaluate_gate(steps, 50, kl, probe, reference)
        assert gate["stop"] and [k for k, v in gate["criteria"].items() if v["triggered"]] == [name], name
    early = _steps(29) + _steps(21, positive_logps=-0.30, first=30)
    gate = grpo_pilot.evaluate_gate(early, 50, 0.08, _probe(0.625), reference)
    assert gate["criteria"]["positive_logps_window_mean"]["value"] == pytest.approx(-0.30)  # steps 31 to 50 only
    # A resumed leg that logged steps 41 to 50 again: the later rows are the ones read, by step number.
    repeated = _steps(50) + _steps(10, positive_logps=-0.40, first=41)
    gate = grpo_pilot.evaluate_gate(repeated, 50, 0.08, _probe(0.625), reference)
    assert gate["criteria"]["positive_logps_window_mean"]["value"] == pytest.approx((10 * -0.21 + 10 * -0.40) / 20)
    with pytest.raises(ValueError, match="are not logged"):
        grpo_pilot.evaluate_gate(_steps(49), 50, 0.08, _probe(0.625), reference)


def test_step_metrics_reads_halos_logged_dictionaries():
    log = ("noise\r{'loss': '0.18', 'grad_norm': '0.57', 'positive/kl_mean': '0'}\n"
           "other\n{'loss': '-0.5', 'epoch': '0.1'}")
    rows = grpo_pilot.step_metrics(log)
    assert rows == [{"loss": 0.18, "grad_norm": 0.57, "positive/kl_mean": 0.0}, {"loss": -0.5, "epoch": 0.1}]


# --- telemetry ---------------------------------------------------------------------------------------------------


def _micro_batch():
    logps = torch.tensor([[-0.1, -0.2, -0.3, 0.0], [-0.9, -0.4, -1.2, 0.0], [-0.5, -0.5, 0.0, 0.0]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 0, 0]])
    advantages = torch.tensor([1.0, -2.0, 0.0])
    floor = -0.8
    clamped = torch.where((advantages < 0).unsqueeze(1), logps.clamp(min=floor), logps)
    values = {"logps": clamped, "logps_unclamped": logps, "pg_objective": torch.exp(clamped) * advantages[:, None]}
    return values, advantages, mask, torch.tensor([8, 8, 4]), torch.tensor([3, 3, 5]), floor


def test_row_records_and_step_summary_weigh_rows_as_halos_numerator_does():
    values, advantages, mask, sizes, ids, floor = _micro_batch()
    rows = grpo_telemetry.row_records(values, advantages, mask, sizes, ids, floor)
    assert [row["tokens"] for row in rows] == [3.0, 3.0, 2.0] and rows[1]["tokens_below_floor"] == 2.0
    summary = grpo_telemetry.step_summary(rows)
    p0 = math.exp(-0.1) + math.exp(-0.2) + math.exp(-0.3)
    p1 = math.exp(-0.8) + math.exp(-0.4) + math.exp(-0.8)              # the floor lifts -0.9 and -1.2 to -0.8
    assert (summary["n_pos_rows"], summary["n_neg_rows"], summary["n_zero_rows"], summary["n_unique_groups"]) == (
        1, 1, 1, 2
    )
    assert summary["net_adv_sum"] == pytest.approx(-1.0)
    assert summary["token_weighted_pos_adv"] == pytest.approx(3 / 8) and summary["token_weighted_neg_adv"] == (
        pytest.approx(-6 / 8)
    )
    assert summary["prob_weighted_pos_contrib"] == pytest.approx(p0 / 8)
    assert summary["prob_weighted_neg_contrib"] == pytest.approx(-2 * p1 / 8)
    weights = 1 / 8 + 1 / 8 + 1 / 4
    assert summary["grpo_net_pg"] == pytest.approx((p0 / 3 / 8 - 2 * p1 / 3 / 8) / weights)
    assert summary["dapo_net_pg"] == pytest.approx((p0 / 8 - 2 * p1 / 8) / (3 / 8 + 3 / 8 + 2 / 4))
    assert summary["neg_clamped_frac"] == pytest.approx(2 / 3)
    assert grpo_telemetry.step_summary(
        grpo_telemetry.row_records(values, advantages, mask, sizes, None, floor)
    )["n_unique_groups"] == ""


def test_clip_columns_and_the_measured_norm():
    assert grpo_telemetry.clip_summary(2.0, 0.5, 0.5) == {
        "grad_norm_pre_clip": 2.0, "grad_norm_post_clip_expected": 0.5, "grad_norm_post_clip_measured": 0.5,
        "was_clipped": 1,
    }
    assert grpo_telemetry.clip_summary(0.3, 0.3, 0.5)["was_clipped"] == 0
    layer = torch.nn.Linear(2, 2)
    layer.weight.grad = torch.tensor([[3.0, 0.0], [0.0, 0.0]])
    layer.bias.grad = torch.tensor([4.0, 0.0])
    assert grpo_telemetry.gradient_norm(layer.parameters()) == pytest.approx(5.0)


def test_the_recorder_wraps_the_trainer_and_writes_one_row_per_logged_step(tmp_path):
    values, advantages, mask, sizes, ids, floor = _micro_batch()
    seen = {"loss": 0, "record": 0}
    callbacks = []
    model = torch.nn.Linear(2, 2)
    model.weight.grad = torch.full((2, 2), 0.25)

    trainer = types.SimpleNamespace(model=model, _live_min_log_prob=floor, add_callback=callbacks.append)
    trainer.compute_loss = lambda model, inputs, **kw: seen.__setitem__("loss", seen["loss"] + 1)
    trainer._record_sign_metrics = lambda *a: seen.__setitem__("record", seen["record"] + 1)
    path = tmp_path / "telemetry.csv"
    grpo_telemetry.TelemetryRecorder(path, max_grad_norm=0.5).install(trainer)
    trainer.compute_loss(model, {"group_size": sizes, "group_id": ids})
    trainer._record_sign_metrics(values, advantages, mask)
    (callback,) = callbacks
    state = types.SimpleNamespace(global_step=1)
    callback.on_pre_optimizer_step(None, state, None, model=model)
    callback.on_step_end(None, state, None)
    callback.on_log(None, state, None, logs={"loss": 0.2, "grad_norm": 2.0, "min_log_prob_restriction": floor})
    callback.on_log(None, state, None, logs={"loss": 0.2})              # a second log of the same step: no row
    assert seen == {"loss": 1, "record": 1}
    (row,) = list(csv.DictReader(path.open(encoding="utf-8")))
    assert row["step"] == "1" and row["n_rows"] == "3" and row["was_clipped"] == "1"
    assert float(row["grad_norm_post_clip_measured"]) == pytest.approx(0.5)
    assert float(row["min_log_prob_restriction"]) == floor and float(row["neg_clamped_frac"]) == pytest.approx(2 / 3)
    trainer._record_sign_metrics(values, advantages, mask)              # a resumed leg logs step 1 again
    callback.on_step_end(None, state, None)
    callback.on_log(None, state, None, logs={"loss": 0.3, "grad_norm": 0.1})
    (again,) = grpo_telemetry.read_steps(path)
    assert again["loss"] == 0.3 and again["was_clipped"] == 0
    model.train(False)                                                  # evaluation rows are not training telemetry
    trainer._record_sign_metrics(values, advantages, mask)
    callback.on_step_end(None, types.SimpleNamespace(global_step=2), None)
    assert grpo_telemetry.step_summary([])["n_rows"] == 0


def _trainer_with_schedule(initial, final):
    scheduler = types.SimpleNamespace(attribute_name="min_log_prob", initial_value=initial, final_value=final)
    return types.SimpleNamespace(
        callback_handler=types.SimpleNamespace(callbacks=[object(), scheduler] if initial is not None else [object()]),
        model=types.SimpleNamespace(min_log_prob=initial), min_log_prob=final,
    )


def test_the_launcher_checks_the_trainer_runs_the_recipes_floor_ramp():
    halo = {"initial_min_log_prob": -0.5, "min_log_prob": -0.8}
    assert train_grpo.require_min_log_prob_schedule(_trainer_with_schedule(-0.5, -0.8), halo)["scheduled"]
    with pytest.raises(RuntimeError, match="min_log_prob schedule"):
        train_grpo.require_min_log_prob_schedule(_trainer_with_schedule(-0.5, -3.0), halo)
    with pytest.raises(RuntimeError, match="min_log_prob schedule"):
        train_grpo.require_min_log_prob_schedule(_trainer_with_schedule(None, None), halo)
    assert not train_grpo.require_min_log_prob_schedule(_trainer_with_schedule(None, None), {"min_log_prob": -3})[
        "scheduled"
    ]


# --- the Halo semantics the recipe relies on, read from Halo's source --------------------------------------------


def _halo_function(relative: str, name: str):
    tree = ast.parse(_source(relative))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace: dict = {"torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), relative, "exec"), namespace)  # noqa: S102
    return namespace[name]


def test_halos_clamp_floors_negative_rows_only_and_passes_no_gradient_below_the_floor():
    clamp = _halo_function("trainers/grpo/objective/offline_loss.py", "clamp_negative_advantage_logps")
    logps = torch.tensor([[-0.2, -1.5], [-0.2, -1.5]], requires_grad=True)
    out = clamp(logps, torch.tensor([1.0, -1.0]), -0.8)
    assert out.tolist() == [[pytest.approx(-0.2), pytest.approx(-1.5)], [pytest.approx(-0.2), pytest.approx(-0.8)]]
    out.sum().backward()
    assert logps.grad.tolist() == [[1.0, 1.0], [1.0, 0.0]]
    ref = torch.tensor([[-1.0, -0.1]])
    assert clamp(ref, torch.tensor([-1.0]), -0.8).tolist() == [[pytest.approx(-0.8), pytest.approx(-0.1)]]
    assert clamp(logps, torch.tensor([1.0, -1.0]), None) is logps
    # The trainer applies the same clamp to the reference log-probs of the row (lifting a low reference).
    assert "clamp_negative_advantage_logps(ref_logps, advantages, min_log_prob)" in _source(
        "trainers/grpo/offline/trainer.py"
    )


def test_halos_floor_ramp_is_linear_in_the_global_step_and_continues_across_a_resume():
    path = REPO / "halo" / "callbacks" / "variable_scheduler.py"
    spec = importlib.util.spec_from_file_location("halo_variable_scheduler", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = types.SimpleNamespace()

    def floor_at(callback, step, max_steps):
        callback.on_train_begin(None, types.SimpleNamespace(max_steps=max_steps), None, model=model)
        callback.on_step_begin(None, types.SimpleNamespace(global_step=step), None, model=model)
        return model.min_log_prob

    first = module.VariableSchedulerCallback("min_log_prob", -0.5, -0.8)
    assert floor_at(first, 0, 150) == pytest.approx(-0.5)
    assert floor_at(first, 75, 150) == pytest.approx(-0.65)
    resumed = module.VariableSchedulerCallback("min_log_prob", -0.5, -0.8)   # a fresh callback in the next leg
    assert floor_at(resumed, 75, 150) == pytest.approx(-0.65)
    assert floor_at(resumed, 150, 150) == pytest.approx(-0.8) == floor_at(resumed, 200, 150)
    logged = 'metrics["min_log_prob_restriction"] = current_min_log_prob'
    assert logged in _source("trainers/grpo/offline/trainer.py")


# --- the recipe and the jobs -------------------------------------------------------------------------------------


def test_the_pilot_recipe_holds_the_stabilized_settings_and_the_b1_start():
    import launcher_common as common  # noqa: PLC0415

    halo, edge = common.load_recipe(PILOT_RECIPE)
    expected = {
        "loss_type": "grpo", "kl_beta": 0.10, "initial_min_log_prob": -0.5, "min_log_prob": -0.8,
        "learning_rate": 5.0e-07, "lr_scheduler_type": "cosine", "warmup_steps": 10, "max_grad_norm": 0.5,
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 16, "num_train_epochs": 1.0,
        "test_size": 0.02, "save_steps": 50, "save_total_limit": 4, "output_dir": "/mnt/halo/runs/grpo_b1_r1b_pilot",
        "policy_gradient_formulation": "prob_weighted", "max_completion_length": 8192, "max_prompt_length": 1024,
    }
    assert {key: halo[key] for key in expected} == expected
    assert edge["telemetry"] is True
    assert edge["start_snap_sha256"] == "33ed86c4f08f85c9de1c6db06a94ca064e2a798bc849fb37476048e99c9bd96f"
    plan = train_grpo.validate_grpo_recipe(halo, edge, "control", "b")
    assert plan["telemetry"] and any("telemetry" in patch for patch in plan["runtime_patches"])


def test_the_pilot_job_runs_its_own_recipe_and_the_gate_job_reads_the_snap_only():
    (pilot,) = launcher.job_commands("grpo-pilot", "r", arm="flagship", rollouts="datasets/p/groups.jsonl",
                                     stop_at_step=50, recipe=launcher.GRPO_PILOT_RECIPE, base={})  # fmt: skip
    assert pilot[2].endswith("grpo_path_b_b1_step600_pilot18b.yaml") and "--set" not in pilot
    assert pilot[pilot.index("--stop-at-step") + 1] == "50"
    (resumed,) = launcher.job_commands("grpo-pilot", "r", arm="control", rollouts="datasets/p/groups.jsonl",
                                       resume="runs/grpo_b1_r1b_pilot-control/checkpoint-50",
                                       recipe=launcher.GRPO_PILOT_RECIPE, base={})  # fmt: skip
    assert resumed[resumed.index("--set") + 1].startswith("resume_from_checkpoint=") and resumed.count("--set") == 1
    (round1,) = launcher.job_commands("grpo-train", "r", arm="control", rollouts="datasets/p/groups.jsonl")
    assert round1[2].endswith("grpo_path_b_b1_step600.yaml") and "warmup_steps=20" in round1    # Round 1 unchanged
    export, kl = launcher.job_commands("grpo-gate", "r", model="runs/x/checkpoint-50", out="checkpoints/x50",
                                       exploratory="configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json")
    assert export[1].endswith("export_w3_ptq.py") and kl[1].endswith("teacher_kl_probe.py")
    assert kl[kl.index("--student") + 1:] [0] == "snapped=/mnt/halo/checkpoints/x50" and "master=" not in " ".join(kl)
    assert {"grpo-pilot", "grpo-gate"} <= set(launcher.JOBS) and not {"grpo-pilot", "grpo-gate"} & set(
        launcher.CPU_JOBS
    )
