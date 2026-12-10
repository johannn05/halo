"""CPU tests of the pre-check tooling of the exploratory pilots: checkpoint health, resume parity, Modal jobs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from quantization import fixed_clip, mixed_precision
from quantization.ste import SCALE_CLAMP_MIN, snap_weight

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
sys.path.insert(0, str(SCRIPTS))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_checks_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


health = _load("fixed_clip_health")
parity = _load("resume_parity")
launcher = _load("modal_train_eval")
PATHS = ["model.layers.0.mlp.up_proj", "model.layers.0.self_attn.q_proj"]
PILOT_A = "configs/edgethink/exploratory/pilot_a_w3_g32_act.json"


def _weights(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {
        f"{path}.weight": (torch.randn(8, 64, generator=generator) * 0.1).to(torch.bfloat16) for path in PATHS
    }


def _spec(tmp_path: Path, stock: dict[str, torch.Tensor]) -> dict:
    """Uniform W3 at group size 32 with clipping factors read off a searched snap of the toy stock weights."""
    indices = {}
    for path in PATHS:
        snap, _ = mixed_precision.snap_weight_clipped(stock[f"{path}.weight"], 3, 32)
        indices[path] = mixed_precision.clip_factor_indices(stock[f"{path}.weight"], snap.scales, 3, 32)
    bits = {kind: 3 for kind in mixed_precision.TARGET_MODULES}
    description = {
        "factors": list(mixed_precision.MSE_CLIP_FACTORS), "group_size": 32, "bits_by_kind": bits,
        "calibration_by_kind": {kind: "mse" for kind in bits}, "snapped_decoder_linear_sha256": "a" * 64,
    }
    written = mixed_precision.save_clip_factors(tmp_path / "clip.safetensors", indices, description)
    config = {
        "name": "toy", "status": "exploratory_diagnostic_not_a_candidate", "stock_model": "toy", "stock_revision": "r",
        "group_size": 32, "default_bits": 3, "bits_by_kind": {}, "fixed_clip_kinds": ["attention", "mlp"],
        "clip_factors": {
            "file": str(tmp_path / "clip.safetensors"), "sha256": written["sha256"], "bytes": written["bytes"],
            "calibration": "mse",
        },
        "reference_snapped_decoder_linear_sha256": "a" * 64,
    }
    (tmp_path / "spec.json").write_text(json.dumps(config), encoding="utf-8")
    return fixed_clip.load_exploratory_quantizer(tmp_path / "spec.json")


def _checkpoint(directory: Path, weights: dict[str, torch.Tensor], **state) -> Path:
    directory.mkdir(parents=True)
    save_file(weights, str(directory / "model.safetensors"))
    for name, value in state.items():
        torch.save(value, directory / f"{name}.pt")
    return directory


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def test_the_stock_model_against_itself_has_moved_nowhere_and_already_holds_clipped_weights(tmp_path):
    stock = _weights(0)
    spec = _spec(tmp_path, stock)
    directory = _checkpoint(tmp_path / "stock", stock)
    report = health.measure(directory, directory, spec, PATHS, None, "cpu")
    overall = report["all"]
    assert overall["layers"] == 2 and sorted(report["by_kind"]) == ["q_proj", "up_proj"]
    assert overall["share_of_codes_changed_from_stock"] == overall["share_of_scales_changed_from_stock"] == 0.0
    assert overall["mean_absmax_ratio_to_stock"] == 1.0
    assert overall["relative_squared_change_of_the_master_weights"] == 0.0
    assert overall["share_of_weights_beyond_their_scale"] == overall["stock_share_of_weights_beyond_their_scale"] > 0
    assert overall["relative_activation_weighted_error_of_the_snap"] is None
    clamped = overall["share_of_weights_clamped_to_the_outermost_code"]
    assert 0 < clamped <= overall["share_of_weights_beyond_their_scale"]
    assert clamped == overall["stock_share_of_weights_clamped_to_the_outermost_code"]


def test_health_counts_what_a_hand_computation_counts(tmp_path):
    stock, trained = _weights(0), _weights(0)
    key = f"{PATHS[0]}.weight"
    trained[key] = (trained[key].float() * 1.5).to(torch.bfloat16)      # every group's absmax grows by half
    trained[key][0, 0] = 9.0                                            # and one weight leaves its group's range
    spec = _spec(tmp_path, stock)
    moments = {path: torch.rand(64) for path in PATHS}
    report = health.measure(
        _checkpoint(tmp_path / "stock", stock), _checkpoint(tmp_path / "trained", trained), spec, PATHS, moments,
        "cpu",
    )
    indices, binding = fixed_clip.verify_clip_factors(spec, {path: (8, 2) for path in PATHS})
    factors = torch.tensor(binding["factors"])[indices[PATHS[0]].long()]
    snap = snap_weight(trained[key], 3, 32, SCALE_CLAMP_MIN, factors, True)
    before = snap_weight(stock[key], 3, 32, SCALE_CLAMP_MIN, factors, True)
    beyond = int((trained[key].float().abs() > 3 * snap.scales.float().repeat_interleave(32, dim=1)).sum())
    up = report["by_kind"]["up_proj"]
    assert up["share_of_weights_beyond_their_scale"] == beyond / 512 and beyond >= 1
    assert up["share_of_codes_changed_from_stock"] == int((snap.codes != before.codes).sum()) / 512
    assert up["share_of_scales_changed_from_stock"] == 1.0
    assert 1.4 < up["mean_absmax_ratio_to_stock"] and report["by_kind"]["q_proj"]["mean_absmax_ratio_to_stock"] == 1.0
    error = mixed_precision.measure_snap_error(trained[key], snap.snapped_weight, moments[PATHS[0]])
    assert up["relative_squared_error_of_the_snap"] == error["squared_error"] / error["weight_squared_norm"]
    assert up["relative_activation_weighted_error_of_the_snap"] == pytest.approx(
        error["weighted_squared_error"] / error["weighted_squared_norm"]
    )
    assert report["by_kind"]["q_proj"]["share_of_codes_changed_from_stock"] == 0.0
    assert 0 < report["all"]["share_of_codes_changed_from_stock"] < up["share_of_codes_changed_from_stock"]


def test_health_refuses_a_checkpoint_without_a_decoder_linear(tmp_path):
    stock = _weights(0)
    spec = _spec(tmp_path, stock)
    partial = {key: value for key, value in stock.items() if "q_proj" not in key}
    with pytest.raises(ValueError, match="1 of 2 tensors are missing"):
        health.measure(
            _checkpoint(tmp_path / "s", stock), _checkpoint(tmp_path / "p", partial), spec, PATHS, None, "cpu"
        )


# ---------------------------------------------------------------------------
# Resume parity
# ---------------------------------------------------------------------------


def _record(first: int, last: int, shift: float = 0.0, *, final: int | None = None, error=None) -> dict:
    logs = [
        {
            "step": step, "loss": 1.0 / step + (shift if step > 2 else 0.0), "learning_rate": 1e-6 * step,
            "grad_norm": 0.5,
        }
        for step in range(first, last + 1)
    ]
    logs.append({"step": last, "eval_loss": 0.25})
    return {
        "logs": logs, "steps": [{"step": step} for step in range(first, last + 1)], "global_step": final or last,
        "max_steps": 963, "error": error,
        "gradients": [{"step": first, "wrapped": 2, "with_gradient": 2, "finite": 2, "nonzero": 2}],
    }


def _runs(tmp_path: Path, staged_last: dict[str, torch.Tensor], optimizer_shift: float = 0.0):
    for step, seed in ((2, 1), (4, 2)):
        weights = _weights(seed)
        same = {"state": {0: {"exp_avg": torch.ones(3)}}}
        _checkpoint(tmp_path / "a" / f"checkpoint-{step}", weights, optimizer=same)
        other = staged_last if step == 4 else weights
        moments = torch.ones(3) + (optimizer_shift if step == 4 else 0.0)
        _checkpoint(tmp_path / "b" / f"checkpoint-{step}", other, optimizer={"state": {0: {"exp_avg": moments}}})
    return tmp_path / "a", tmp_path / "b"


def test_two_identical_runs_are_a_bit_exact_resume(tmp_path):
    spec = _spec(tmp_path, _weights(0))
    first, second = _runs(tmp_path, _weights(2))
    result = parity.compare_runs([_record(1, 4)], [_record(1, 2), _record(3, 4)], first, second, (2, 4), spec, PATHS)
    assert result["passed"] and result["resume_bit_exact"]
    assert result["two_fresh_processes_agree_bit_for_bit_at_the_boundary"]
    assert result["continuity"] == {
        "resumed_process_took_steps": [3, 4], "resumed_process_ended_at": 4, "planned_steps": [963], "errors": [],
        "clean": True,
    }
    assert result["checkpoints"]["4"]["snapped"] == {
        "layers": 2, "layers_differing": 0, "share_of_codes_differing": 0.0, "every_snapped_tensor_identical": True,
    }
    assert result["held_out_loss"]["staged"] == {2: 0.25, 4: 0.25}
    assert result["gradients"]["every_wrapped_layer_held_a_finite_gradient"]


def test_a_run_that_differs_after_the_resume_is_not_called_bit_exact_and_fails_beyond_the_tolerance(tmp_path):
    spec = _spec(tmp_path, _weights(0))
    moved = _weights(2)
    key = f"{PATHS[0]}.weight"
    moved[key] = (moved[key].float() * 2).to(torch.bfloat16)
    first, second = _runs(tmp_path, moved, optimizer_shift=0.5)
    close = parity.compare_runs(
        [_record(1, 4)], [_record(1, 2), _record(3, 4, shift=0.004)], first, second, (2, 4), spec, PATHS
    )
    assert close["passed"] and not close["resume_bit_exact"] and close["tolerance"]["within_tolerance"]
    result = parity.compare_runs(
        [_record(1, 4)], [_record(1, 2), _record(3, 4, shift=0.125)], first, second, (2, 4), spec, PATHS
    )
    assert not result["passed"] and not result["resume_bit_exact"]     # continuous and finite, but another run
    assert result["tolerance"]["loss_difference_allowed_after_the_boundary"] == parity.LOSS_TOLERANCE
    far = _record(3, 4, shift=0.004)
    far["logs"][-1]["eval_loss"] = 0.5                                 # the held-out loss decides too
    assert not parity.compare_runs([_record(1, 4)], [_record(1, 2), far], first, second, (2, 4))["passed"]
    assert result["two_fresh_processes_agree_bit_for_bit_at_the_boundary"]
    assert result["logs"]["loss"] == {
        "identical_at_every_step": False, "first_differing_step": 3, "max_abs_difference_to_the_boundary": 0.0,
        "max_abs_difference_after_the_boundary": 0.125,
    }
    last = result["checkpoints"]["4"]
    assert last["files_differing"] == ["model.safetensors", "optimizer.pt"] and not last["every_state_file_identical"]
    assert last["tensors_of_differing_files"]["optimizer.pt"]["max_abs_difference"] == 0.5
    assert last["tensors_of_differing_files"]["model.safetensors"]["tensors_differing"] == 1
    assert last["snapped"]["layers_differing"] == 1 and not last["snapped"]["every_snapped_tensor_identical"]
    assert result["checkpoints"]["2"]["every_state_file_identical"]


@pytest.mark.parametrize(
    "staged,reason",
    [
        ([_record(1, 2), _record(4, 4)], "the resumed process skipped a step"),
        ([_record(1, 2), _record(3, 4, error="RuntimeError: boom")], "a process raised"),
        ([_record(1, 2), _record(3, 3)], "the resumed process stopped early"),
    ],
)
def test_a_broken_resume_fails(tmp_path, staged, reason):
    first, second = _runs(tmp_path, _weights(2))
    assert not parity.compare_runs([_record(1, 4)], staged, first, second, (2, 4))["passed"], reason


def test_a_learning_rate_off_the_schedule_or_a_missing_gradient_fails(tmp_path):
    first, second = _runs(tmp_path, _weights(2))
    resumed = _record(3, 4)
    resumed["logs"][0]["learning_rate"] = 9e-6
    result = parity.compare_runs([_record(1, 4)], [_record(1, 2), resumed], first, second, (2, 4))
    assert not result["passed"] and result["logs"]["learning_rate"]["first_differing_step"] == 3
    blind = _record(3, 4)
    blind["gradients"] = [{"step": 3, "wrapped": 2, "with_gradient": 2, "finite": 1, "nonzero": 2}]
    assert not parity.compare_runs([_record(1, 4)], [_record(1, 2), blind], first, second, (2, 4))["passed"]
    nan = _record(3, 4)
    nan["logs"][0]["loss"] = float("nan")
    assert not parity.compare_runs([_record(1, 4)], [_record(1, 2), nan], first, second, (2, 4))["passed"]


# ---------------------------------------------------------------------------
# Modal jobs
# ---------------------------------------------------------------------------


def _flag(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def _settings(command: list[str]) -> dict:
    values = [command[index + 1] for index, item in enumerate(command) if item == "--set"]
    return {item.partition("=")[0]: json.loads(item.partition("=")[2]) for item in values}


def test_a_job_restarts_at_a_later_command_and_at_no_command_outside_it():
    commands = launcher.precheck_resume_commands("r1", out="runs/precheck_3a", exploratory=PILOT_A)
    assert launcher.remaining_commands(commands) == commands
    rest = launcher.remaining_commands(commands, 3)
    assert rest == commands[2:] and _flag(rest[0], "--stop-at-step") == "50"
    assert "resume_from_checkpoint" in _settings(rest[0])
    assert launcher.remaining_commands(commands, len(commands)) == commands[-1:]
    for first in (0, -1, len(commands) + 1):
        with pytest.raises(SystemExit, match=f"between 1 and {len(commands)}, got {first}"):
            launcher.remaining_commands(commands, first)


def test_the_resume_precheck_runs_50_against_25_plus_25_on_one_schedule():
    commands = launcher.precheck_resume_commands(
        "r1", out="runs/precheck_3a", exploratory=PILOT_A, sets="learning_rate=6.0e-6;warmup_steps=40"
    )
    uninterrupted, staged, resumed, compared = commands[:4]
    assert [_flag(c, "--stop-at-step") for c in (uninterrupted, staged, resumed)] == ["50", "25", "50"]
    for command in (uninterrupted, staged, resumed):
        settings = _settings(command)
        assert _flag(command, "--exploratory-quantizer") == f"/opt/edgethink/{PILOT_A}"
        assert settings["model_name_or_path"] == "google/gemma-4-E4B-it"
        assert settings["model_revision"] == launcher.MODEL_REVISION
        assert settings["dataset"] == ["/mnt/halo/datasets/mix_55_22_13_10_correct/dataset"]
        assert (settings["learning_rate"], settings["warmup_steps"]) == (6e-6, 40)
        assert (settings["save_steps"], settings["eval_steps"], settings["eval_on_start"]) == (25, 25, True)
        assert "max_steps" not in settings and "num_train_epochs" not in settings   # the recipe's one full epoch
        assert "overwrite_output_dir" not in settings
    assert _settings(uninterrupted)["output_dir"] == "/mnt/halo/runs/precheck_3a/uninterrupted"
    assert _settings(staged)["output_dir"] == _settings(resumed)["output_dir"] == "/mnt/halo/runs/precheck_3a/staged"
    assert "resume_from_checkpoint" not in _settings(staged)
    assert _settings(resumed)["resume_from_checkpoint"] == "/mnt/halo/runs/precheck_3a/staged/checkpoint-25"
    records = [_flag(c, "--smoke-metrics") for c in (uninterrupted, staged, resumed)]
    assert len(set(records)) == 3
    assert compared[compared.index("--uninterrupted-records") + 1] == records[0]
    assert compared[compared.index("--staged-records") + 1:compared.index("--staged-records") + 3] == records[1:]
    assert compared[compared.index("--steps") + 1:compared.index("--steps") + 3] == ["25", "50"]
    health_commands = [c for c in commands[4:] if c[1].endswith("fixed_clip_health.py")]
    assert [_flag(c, "--checkpoint") for c in health_commands] == [
        "/mnt/halo/runs/precheck_3a/uninterrupted/checkpoint-25",
        "/mnt/halo/runs/precheck_3a/uninterrupted/checkpoint-50",
    ]


def test_checkpoint_health_exports_under_the_pilot_quantizer_and_probes_teacher_and_master():
    stock = launcher.checkpoint_health_commands("r1", model="stock", out="checkpoints/a_step0", exploratory=PILOT_A)
    trained = launcher.checkpoint_health_commands(
        "r1", model="runs/a/checkpoint-400", out="checkpoints/a_step400", exploratory=PILOT_A, label="step400"
    )
    snapshot = f"/mnt/halo/hf/hub/models--google--gemma-4-E4B-it/snapshots/{launcher.MODEL_REVISION}"
    assert _flag(stock[0], "--checkpoint") == _flag(stock[0], "--stock") == snapshot
    assert "--model" not in stock[1] and _flag(stock[1], "--exploratory-quantizer").endswith("pilot_a_w3_g32_act.json")
    assert _flag(trained[1], "--model") == "/mnt/halo/runs/a/checkpoint-400"
    assert _flag(trained[1], "--aux-from") == "google/gemma-4-E4B-it"
    assert _flag(trained[1], "--exploratory-quantizer").endswith("pilot_a_w3_g32_act.json")
    from_teacher, from_master = trained[2], trained[3]
    assert _flag(from_teacher, "--teacher") == snapshot
    assert from_teacher[from_teacher.index("--student") + 1:from_teacher.index("--student") + 3] == [
        "master=/mnt/halo/runs/a/checkpoint-400", "snapped=/mnt/halo/checkpoints/a_step400",
    ]
    assert _flag(from_master, "--teacher") == "/mnt/halo/runs/a/checkpoint-400"
    assert _flag(from_master, "--student") == "snapped=/mnt/halo/checkpoints/a_step400"
    assert _flag(trained[0], "--out").endswith("/step400_health.json")
    for bad in ("/abs/x.json", "../x.json", "configs/x.yaml"):
        with pytest.raises(ValueError, match="relative to the checkout"):
            launcher.checkpoint_health_commands("r1", model="stock", out="checkpoints/x", exploratory=bad)
    # A run's start as a second reference: the same health pass against it, then the export and probes as before.
    started = launcher.checkpoint_health_commands(
        "r1", model="runs/g/checkpoint-9", out="checkpoints/g9", exploratory=PILOT_A, label="g9",
        reference="runs/b1/pinned/checkpoint-600",
    )
    assert len(started) == len(trained) + 1
    assert [_flag(c, "--stock") for c in started[:2]] == [snapshot, "/mnt/halo/runs/b1/pinned/checkpoint-600"]
    assert [_flag(c, "--checkpoint") for c in started[:2]] == ["/mnt/halo/runs/g/checkpoint-9"] * 2
    assert _flag(started[1], "--out").endswith("/g9_health_from_start.json")
    assert _flag(started[1], "--exploratory-quantizer") == _flag(started[0], "--exploratory-quantizer")
    assert started[2][1].endswith("export_w3_ptq.py") or "--model" in started[2]


def test_a_pilot_keeps_the_recipes_schedule_and_the_default_job_is_unchanged():
    plain = launcher.qad_train_commands("r1", stop_at_step=250)[0]
    assert "--exploratory-quantizer" not in plain and _settings(plain) == {
        "dataset": ["/mnt/halo/datasets/mix_75_25_v4/dataset"]
    }
    assert _flag(plain, "--smoke-metrics") == "/mnt/halo/train_eval/r1/qad_train_to250.json"
    pilot = launcher.qad_train_commands(
        "r1", stop_at_step=400, exploratory=PILOT_A,
        sets=launcher.pilot_sets("runs/pilot_a", "learning_rate=6.0e-6;warmup_steps=40;save_steps=200"),
    )[0]
    settings = _settings(pilot)
    assert settings["output_dir"] == "/mnt/halo/runs/pilot_a" and settings["save_steps"] == 200
    assert _flag(pilot, "--stop-at-step") == "400" and "max_steps" not in settings
    assert launcher.export_ptq_commands("r1") == [
        ["python", "/opt/edgethink/scripts/edgethink/export_w3_ptq.py", "--out", "/mnt/halo/checkpoints/w3_ptq_g64"]
    ]


def test_pinning_copies_outside_the_rotation_and_refuses_an_existing_destination():
    command = launcher.pin_checkpoint_commands(
        "r1", model="runs/pilot_a/checkpoint-400", out="runs/pilot_a/pinned/checkpoint-400"
    )[0]
    script = command[2]
    assert command[:2] == ["bash", "-c"] and "set -euo pipefail" in script
    assert "test ! -e /mnt/halo/runs/pilot_a/pinned/checkpoint-400" in script
    assert "cp -r /mnt/halo/runs/pilot_a/checkpoint-400 /mnt/halo/runs/pilot_a/pinned/checkpoint-400" in script
    assert "cp /mnt/halo/runs/pilot_a/edgethink_quantizer.json /mnt/halo/runs/pilot_a/pinned/checkpoint-400/" in script
    assert "sha256sum" in script and "PINNED_IDENTICAL" in script
    assert {"precheck-resume", "checkpoint-health", "pin-checkpoint"} <= set(launcher.JOBS)
    assert "pin-checkpoint" in launcher.CPU_JOBS and "precheck-resume" not in launcher.CPU_JOBS


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("sha256sum") is None, reason="needs bash")
def test_storage_verification_passes_intact_copies_and_fails_a_changed_or_extra_file(tmp_path):
    def write(path, data):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    for step in ("checkpoint-400", "checkpoint-800"):
        pinned = tmp_path / "runs" / "a" / "pinned" / step
        for name, data in (("model.safetensors", step.encode()), ("optimizer.pt", b"o" + step.encode()),
                           ("edgethink_quantizer.json", b"{}")):  # fmt: skip
            write(f"runs/a/pinned/{step}/{name}", data)
        files = sorted(pinned.iterdir())
        listing = "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  ./{f.name}\n" for f in files)
        (pinned / "pinned_sha256.txt").write_bytes(listing.encode())
    write("runs/a/checkpoint-800/model.safetensors", b"checkpoint-800")
    write("runs/a/checkpoint-800/optimizer.pt", b"ocheckpoint-800")
    write("checkpoints/x/model.safetensors", b"x")
    (command,) = launcher.verify_storage_commands("r1", files=["checkpoints/x/model.safetensors"])
    assert command[:2] == ["bash", "-c"] and "rm " not in command[2]
    script = command[2].replace("/mnt/halo", tmp_path.as_posix())

    def run():
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, stdin=subprocess.DEVNULL)

    result = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PINNED_VERIFIED runs/a/pinned/checkpoint-400" in result.stdout
    assert "DUPLICATE_IDENTICAL runs/a/checkpoint-800" in result.stdout
    assert hashlib.sha256(b"x").hexdigest() in result.stdout
    write("runs/a/checkpoint-800/optimizer.pt", b"changed")
    assert run().returncode != 0 and "DUPLICATE_DIFFERS runs/a/checkpoint-800" in run().stdout
    write("runs/a/checkpoint-800/optimizer.pt", b"ocheckpoint-800")
    write("runs/a/checkpoint-800/stray.bin", b"s")
    assert "DUPLICATE_HOLDS_OTHER_FILES runs/a/checkpoint-800" in run().stdout
    (tmp_path / "runs/a/pinned/checkpoint-400/edgethink_quantizer.json").unlink()
    assert "MISSING_SIDECAR runs/a/pinned/checkpoint-400" in run().stdout
    assert "verify-storage" in launcher.JOBS and "verify-storage" in launcher.CPU_JOBS


def test_the_b1_grpo_smoke_trains_both_arms_resumes_one_and_exports_it_all_on_the_container_disk():
    commands = launcher.grpo_b1_smoke_commands("r1", rollouts="datasets/grpo_signal_b1_step600/groups.jsonl")
    control, copy, resumed, flagship, export = commands
    for command, arm in ((control, "control"), (resumed, "control"), (flagship, "flagship")):
        assert command[2].endswith("configs/edgethink/recipes/grpo_path_b_b1_step600.yaml")
        assert _flag(command, "--arm") == arm and _flag(command, "--path") == "b"
        assert _flag(command, "--rollouts") == "/mnt/halo/datasets/grpo_signal_b1_step600/groups.jsonl"
        settings = _settings(command)
        assert settings["max_steps"] == 2 and settings["output_dir"].startswith("/tmp/")   # nothing on the Volume
        assert "model_name_or_path" not in settings and "learning_rate" not in settings     # the recipe's own
    assert _settings(control)["save_steps"] == 1 and _settings(flagship)["save_strategy"] == "no"
    assert _settings(resumed)["resume_from_checkpoint"] == "/tmp/edgethink_smoke/r1/resume-control/checkpoint-1"
    assert "cp -r /tmp/edgethink_smoke/r1/run-control/checkpoint-1 /tmp/edgethink_smoke/r1/resume-control/" in copy[2]
    assert _flag(export, "--model") == "/tmp/edgethink_smoke/r1/run-control/checkpoint-2"
    assert _flag(export, "--exploratory-quantizer").endswith("pilot_b1_w4_attn_down_act.json")
    records = [_flag(c, "--smoke-metrics") for c in (control, resumed, flagship)]
    assert records == [f"/mnt/halo/train_eval/r1/{name}.json" for name in ("control", "control_resumed", "flagship")]
    assert "grpo-b1-smoke" in launcher.JOBS and "grpo-b1-smoke" not in launcher.CPU_JOBS


def test_round1_legs_share_their_settings_and_the_alignment_check_reads_both_halves():
    legs = {
        arm: launcher.grpo_train_commands("r1", arm=arm, rollouts="datasets/s/groups.jsonl")[0]
        for arm in ("control", "flagship")
    }
    settings = {arm: _settings(command) for arm, command in legs.items()}
    assert settings["control"] == settings["flagship"] == {
        "output_dir": "/mnt/halo/runs/grpo_b1_r1", "warmup_steps": 20, "save_strategy": "steps", "save_steps": 250,
        "save_total_limit": 2, "eval_strategy": "no", "generate_eval_examples": False, "logging_steps": 1,
        "report_to": "none",
    }  # the arm suffix is added by the launcher; learning rate, schedule, batch and KL are the recipe's
    assert "--stop-at-step" not in legs["control"]
    paused = launcher.grpo_train_commands(
        "r1", arm="flagship", rollouts="datasets/s/groups.jsonl", stop_at_step=983,
        resume="runs/grpo_b1_r1-flagship/checkpoint-500", sets="save_steps=983",
    )[0]  # fmt: skip
    assert _flag(paused, "--stop-at-step") == "983" and _settings(paused)["save_steps"] == 983
    assert _settings(paused)["resume_from_checkpoint"] == "/mnt/halo/runs/grpo_b1_r1-flagship/checkpoint-500"
    (check,) = launcher.grpo_alignment_commands(
        "r1", rollouts="datasets/s/groups.jsonl", completions=["a.jsonl", "b.jsonl"]
    )
    assert check[check.index("--token-alignment") + 1:] == ["/mnt/halo/a.jsonl", "/mnt/halo/b.jsonl"]
    assert "grpo-alignment" in launcher.CPU_JOBS and "grpo-train" not in launcher.CPU_JOBS


def test_the_volume_audit_only_reads():
    (command,) = launcher.volume_usage_commands("r1")
    script = command[2]
    assert command[:2] == ["bash", "-c"] and script.startswith("cd /mnt/halo;")
    assert "du -sb -- */" in script and "du -b --max-depth=2" in script and "pinned_sha256.txt" in script
    for writer in ("rm ", "mv ", "cp ", ">", "tee", "truncate"):
        assert writer not in script.replace("< $f", ""), writer
    assert "volume-usage" in launcher.JOBS and "volume-usage" in launcher.CPU_JOBS
    assert launcher.job_commands("volume-usage", "r1") == [command]


def test_the_smoke_precheck_trains_a_few_steps_then_measures_that_checkpoint():
    pilot_b = "configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json"
    commands = launcher.precheck_smoke_commands(
        "r1", out="runs/precheck_3b", exploratory=pilot_b, sets="learning_rate=5.0e-6;warmup_steps=30;max_steps=600"
    )
    train, health_command, export = commands[:3]
    settings = _settings(train)
    assert _flag(train, "--stop-at-step") == "5" and settings["max_steps"] == 600      # stopped, not shortened
    assert (settings["save_steps"], settings["eval_steps"], settings["eval_on_start"]) == (5, 5, True)
    assert settings["output_dir"] == "/mnt/halo/runs/precheck_3b/run"
    assert _flag(train, "--exploratory-quantizer").endswith("pilot_b1_w4_attn_down_act.json")
    checkpoint = "/mnt/halo/runs/precheck_3b/run/checkpoint-5"
    assert _flag(health_command, "--checkpoint") == _flag(export, "--model") == checkpoint
    assert _flag(export, "--out") == "/mnt/halo/runs/precheck_3b/snapped_step5" and len(commands) == 5
    assert "precheck-smoke" in launcher.JOBS and "precheck-smoke" not in launcher.CPU_JOBS
