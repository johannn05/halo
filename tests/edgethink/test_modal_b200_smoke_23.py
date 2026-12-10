"""The B200 compatibility smoke: its budget gate, its plan, the in-Sandbox parts and the RTX contrast."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import combined_deploy_21c3 as c3  # noqa: E402
import conventional_w4_23 as control  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import h3_affine_23 as wave_c  # noqa: E402
import modal_b200_smoke_23 as smoke  # noqa: E402
import modal_pack_22f as runner  # noqa: E402
import modal_train_eval as base  # noqa: E402

pytestmark = pytest.mark.cpu

QAT, HYBRID, FALLBACK = smoke.TARGETS
ARM_B = (HYBRID, FALLBACK)
AFFINE_ON_VOLUME = "/mnt/halo/b200_smoke_23/inputs_h3_qat_23/affine_params_conv_w4_h3_affine.safetensors"
TRAINED_SHA256 = "441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe"
LISTED_USD_PER_HOUR = smoke.B200_USD_PER_SECOND * 3600
HUMMING, MARLIN = "HummingLinearKernel", "MarlinLinearKernel"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _requests(path: Path) -> Path:
    rows = [
        {"id": f"{suite}::{index}", "prompt": f"{suite} {index}", "seed": index, "max_tokens": 8}
        for suite in ("ifeval", "mmlu_pro_non_math", "dev_math", "bfcl_tool_use")
        for index in range(3)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    return path


def _frozen(root: Path) -> Path:
    """A log directory whose frozen manifests pin three request files under ``root``."""
    log_dir = root / "frozen"
    log_dir.mkdir()
    files = {name: _requests(root / f"{name}.jsonl") for name in ("seed0", "plain", "concise")}
    facts = {name: {"path": str(path), "sha256": _sha256(path)} for name, path in files.items()}
    (log_dir / bench.REQUESTS_MANIFEST).write_text(json.dumps({"seeds": {"0": facts["seed0"]}}), encoding="utf-8")
    (log_dir / bench.SERVING_MANIFEST).write_text(
        json.dumps({"prompt_set": {"plain": facts["plain"], "concise": facts["concise"]}}), encoding="utf-8"
    )
    return log_dir


def _probe_body(kernels: dict[str, str], histogram: dict[str, int]) -> dict[str, Any]:
    return {
        "load_seconds": 150.0,
        "nvidia_smi_used_total_mib": "150000, 183359",
        "gpu_inspect": {
            "ple_module": {
                "quant_method": "CompressedTensorsEmbeddingWNA16Int", "has_bf16_weight": False,
                "total_gpu_bytes": 1_453_326_352,
            },
            "embed_tokens_module": {"quant_method": "UnquantizedEmbeddingMethod"},
            "decoder_linears": {label: {"kernel": kernel} for label, kernel in kernels.items()},
            "non_decoder_linears": {"per_layer_projection": {"quant_method": "UnquantizedLinearMethod"}},
            "linear_kernel_histogram": histogram,
        },
        "gpu_inspect_error": None,
        "post_gen_cuda": {"torch_cuda_max_memory_allocated_gib": 151.2},
        "has_non_finite_logprob": False,
        "parity": [{"id": "dev_math::0"}],
        "single_request_latency": {"median_ms_per_token": 4.1, "records": [{"tokens": 256}, {"tokens": 200}]},
        "throughput": {"completion_tokens": 30000, "tokens_per_second": 1500.0},
    }  # fmt: skip


def _expected_body(name: str) -> dict[str, Any]:
    decoder = bench.TARGETS[name].decoder
    return _probe_body(dict(bench.DECODERS[decoder].kernels), bench.expected_kernel_histogram(decoder))


class Children:
    """Stands in for ``c3._child``: writes what each CLI would have written and records the calls."""

    def __init__(self, packed_sha: dict[str, str], bodies: dict[str, dict[str, Any]]) -> None:
        self.packed_sha, self.bodies, self.packed_bytes = packed_sha, bodies, dict(smoke.PACKED_BYTES)
        self.calls: list[tuple[str, int]] = []
        self.commands: dict[str, list[str]] = {}

    def __call__(self, command: Sequence[str], log: Path, timeout: int) -> dict[str, Any]:
        part = next(word for word in command if word in ("gpu-facts", "verify-packed", "serve-probe", "parity-probe"))
        self.calls.append((part, timeout))
        self.commands[part] = list(command)
        out = Path(command[command.index("--out") + 1])
        name = Path(command[command.index("--model") + 1]).name if "--model" in command else ""
        if part == "gpu-facts":
            out.write_text(json.dumps({"device_name": "NVIDIA B200", "compute_capability": [10, 0]}), encoding="utf-8")
        elif part == "verify-packed":
            report = {
                "passed": True, "model_safetensors_sha256": self.packed_sha[name],
                "model_safetensors_bytes": self.packed_bytes[name],
            }  # fmt: skip
            out.write_text(json.dumps(report), encoding="utf-8")
        elif part == "serve-probe":
            out.write_text(json.dumps(self.bodies[name]), encoding="utf-8")
        else:
            out.write_text(json.dumps({"prompts": 16, "load_seconds": 150.0, "has_non_finite_logprob": False,
                                       "parity": []}), encoding="utf-8")  # fmt: skip
        return {"returncode": 0, "seconds": 1.0, "log": str(log), "tail": [], "kernels_named": [],
                "weights_gib": 5.88, "kv_cache_gib": 140.0, "kv_cache_tokens": 1, "error_lines": []}  # fmt: skip


class Sandbox:
    """A plan, its packed targets and its children on disk, with the module pointed at them."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch, targets: Sequence[str] = ARM_B) -> None:
        self.root, self.out = root, root / "out"
        requests = _requests(root / "requests.jsonl")
        packed = {}
        for name in targets:
            packed[name] = root / "volume" / name
            packed[name].mkdir(parents=True)
            (packed[name] / "model.safetensors").write_bytes(name.encode())
            (packed[name] / "SHA256SUMS").write_text(
                f"{'0' * 64}  config.json\n{_sha256(packed[name] / 'model.safetensors')}  model.safetensors\n",
                encoding="utf-8",
            )
        self.children = Children(
            {name: _sha256(path / "model.safetensors") for name, path in packed.items()},
            {name: _expected_body(name) for name in targets},
        )
        self.plan = {
            "smoke": smoke.APP_NAME, "run_id": "t", "gpu_requested": smoke.GPU, "image": base.VLLM_IMAGE,
            "targets": list(targets), "parts": list(smoke.PARTS), "budget_seconds": 10_000,
            "requests": str(requests), "requests_sha256": _sha256(requests),
            "packed": {name: str(path) for name, path in packed.items()}, "publish_dir": str(root / "published"),
        }  # fmt: skip
        monkeypatch.setattr(c3, "_child", self.children)
        monkeypatch.setattr(smoke, "WORK_DIR", str(root / "work"))

    def run(self, used: float = 0.0) -> tuple[int, dict[str, Any]]:
        """Run the plan as if the Sandbox's command had started ``used`` seconds ago."""
        plan_file = self.root / "plan.json"
        plan_file.write_text(json.dumps(self.plan), encoding="utf-8")
        code = smoke.run_smoke(argparse.Namespace(plan=plan_file, out_dir=self.out, started_epoch=time.time() - used))
        return code, json.loads((Path(self.plan["publish_dir"]) / "report.json").read_text(encoding="utf-8"))

    def run_target(self, name: str, remaining: Callable[[], float]) -> tuple[str, dict[str, Any]]:
        self.out.mkdir(exist_ok=True)
        record: dict[str, Any] = {"target": name}
        verdict = smoke.run_target(
            name, self.plan, record, work=self.root / "work", out=self.out, prompts_file=self.root / "prompts.json",
            remaining=remaining, publish=lambda: None,
        )  # fmt: skip
        return verdict, record


def _launch_args(tmp_path: Path, *extra: str) -> list[str]:
    return ["--log-dir", str(tmp_path / "logs"), "--run-id", "t1", *extra]


def _refuse_to_launch(*args: Any, **options: Any) -> dict[str, Any]:
    raise AssertionError("a Sandbox was started")


# ---------------------------------------------------------------------------
# Budget gate
# ---------------------------------------------------------------------------


def test_the_smoke_takes_the_longest_timeout_the_cap_leaves_and_never_passes_it():
    gate = smoke.smoke_budget(0.0, LISTED_USD_PER_HOUR)
    per_second = smoke.smoke_usd_per_second(LISTED_USD_PER_HOUR)
    assert gate["timeout_s"] == int(smoke.CAP_DOLLARS / per_second) == 611
    assert gate["worst_case_gross_usd"] <= smoke.CAP_DOLLARS < (gate["timeout_s"] + 1) * per_second
    spent = smoke.smoke_budget(0.12, LISTED_USD_PER_HOUR)
    assert spent["timeout_s"] == int((smoke.CAP_DOLLARS - 0.12) / per_second) < gate["timeout_s"]
    assert spent["worst_case_gross_usd"] == pytest.approx(0.12 + spent["timeout_s"] * per_second, abs=1e-4)
    # A cheap enough GPU stops at what both targets need, not at the cap.
    assert smoke.smoke_budget(0.0, 3.0)["timeout_s"] == smoke.SMOKE_MAX_TIMEOUT_S


def test_the_sandbox_price_counts_the_gpu_and_the_cpu_and_memory_limits():
    per_second = smoke.smoke_usd_per_second(7.2)
    assert per_second == pytest.approx(
        0.002 + smoke.SMOKE_CPU * runner.SANDBOX_USD_PER_CORE_SECOND
        + smoke.SMOKE_MEMORY_MB / 1024 * runner.SANDBOX_USD_PER_GIB_SECOND
    )  # fmt: skip
    assert per_second > 0.002


@pytest.mark.parametrize(
    ("spent", "price", "timeout"),
    [
        (0.0, LISTED_USD_PER_HOUR, 612),  # one second over the cap
        (0.0, 14.0, None),  # the cap leaves less than the lead candidate's probe needs
        (0.60, LISTED_USD_PER_HOUR, None),  # what is already spent leaves too little
        (0.0, LISTED_USD_PER_HOUR, smoke.SMOKE_MIN_TIMEOUT_S - 1),
        (-0.01, LISTED_USD_PER_HOUR, None),
        (0.0, 0.0, None),
    ],
)
def test_the_smoke_is_refused_over_the_cap_or_under_the_shortest_useful_timeout(spent, price, timeout):
    with pytest.raises(SystemExit):
        smoke.smoke_budget(spent, price, timeout)


def test_the_pack_is_refused_unless_the_cap_still_holds_the_shortest_smoke():
    gate = smoke.pack_budget(0.0, ARM_B, LISTED_USD_PER_HOUR)
    assert gate["timeout_s"] == runner.SWEEP_PACK_TIMEOUT_S[0] + 2 * runner.SWEEP_PACK_TIMEOUT_S[1]
    assert gate["memory_mb"] == runner.PACK_MEMORY_MB
    assert gate["worst_case_usd"] == runner.sandbox_dollars(gate["timeout_s"], runner.PACK_CPU, runner.PACK_MEMORY_MB)
    reserve = smoke.SMOKE_MIN_TIMEOUT_S * smoke.smoke_usd_per_second(LISTED_USD_PER_HOUR)
    assert gate["worst_case_gross_usd"] == pytest.approx(gate["worst_case_usd"] + reserve, abs=1e-4)
    room = smoke.CAP_DOLLARS - gate["worst_case_usd"] - reserve
    smoke.pack_budget(room - 0.01, ARM_B, LISTED_USD_PER_HOUR)
    with pytest.raises(SystemExit, match="budget gate"):
        smoke.pack_budget(room + 0.01, ARM_B, LISTED_USD_PER_HOUR)


def test_the_pack_of_a_trained_master_is_given_the_overlays_time_and_memory_under_the_same_cap():
    gate = smoke.pack_budget(0.0, [QAT], LISTED_USD_PER_HOUR)
    plain = runner.SWEEP_PACK_TIMEOUT_S[0] + runner.SWEEP_PACK_TIMEOUT_S[1]
    assert gate["timeout_s"] == plain + smoke.OVERLAY_TIMEOUT_S == 1020
    assert gate["memory_mb"] == smoke.OVERLAY_MEMORY_MB > runner.PACK_MEMORY_MB
    assert gate["worst_case_usd"] == runner.sandbox_dollars(1020, runner.PACK_CPU, smoke.OVERLAY_MEMORY_MB)
    reserve = smoke.SMOKE_MIN_TIMEOUT_S * smoke.smoke_usd_per_second(LISTED_USD_PER_HOUR)
    assert gate["shortest_smoke_reserve_usd"] == pytest.approx(reserve, abs=1e-4)
    assert gate["worst_case_usd"] + reserve <= smoke.CAP_DOLLARS
    # The shortest smoke is still affordable after a pack that ran to its timeout.
    assert smoke.smoke_budget(gate["worst_case_usd"], LISTED_USD_PER_HOUR)["timeout_s"] >= smoke.SMOKE_MIN_TIMEOUT_S
    room = smoke.CAP_DOLLARS - gate["worst_case_usd"] - reserve
    with pytest.raises(SystemExit, match="budget gate"):
        smoke.pack_budget(room + 0.01, [QAT], LISTED_USD_PER_HOUR)
    # Every target at once does not fit under the cap: the lead candidate's pack is the default.
    with pytest.raises(SystemExit, match="budget gate"):
        smoke.pack_budget(0.0, smoke.TARGETS, LISTED_USD_PER_HOUR)
    both = smoke.pack_budget(0.0, [QAT, HYBRID], 3.0)
    assert both["timeout_s"] == 1020 + runner.SWEEP_PACK_TIMEOUT_S[1] and both["memory_mb"] == smoke.OVERLAY_MEMORY_MB


# ---------------------------------------------------------------------------
# Plan and commands
# ---------------------------------------------------------------------------


def test_the_plan_names_every_path_as_the_sandbox_sees_it():
    gate = smoke.smoke_budget(0.0, LISTED_USD_PER_HOUR)
    assert smoke.TARGETS == ("h3_qat_ple_int4", "arm_b_mixed_w3w4_ple_int4", "arm_b_marlin_ple_int8")
    assert smoke.build_plan("r0", smoke.TARGETS, smoke.PARTS, gate, "ab" * 32)["packed"][QAT] == (
        "/mnt/halo/checkpoints/packed_23e_h3_qat_ple_int4"
    )
    plan = smoke.build_plan("r1", ARM_B, ("parity", "probe"), gate, "ab" * 32)
    assert plan["targets"] == [HYBRID, FALLBACK] == ["arm_b_mixed_w3w4_ple_int4", "arm_b_marlin_ple_int8"]
    assert plan["parts"] == ["probe", "parity"]
    assert plan["budget_seconds"] == gate["timeout_s"] - smoke.SMOKE_OVERHEAD_SECONDS
    assert plan["requests"] == "/mnt/halo/b200_smoke_23/r1/inputs/requests_seed0.jsonl"
    assert plan["requests_sha256"] == "ab" * 32
    assert plan["packed"][HYBRID] == "/mnt/halo/checkpoints/packed_23e_arm_b_mixed_w3w4_ple_int4"
    assert plan["publish_dir"] == "/mnt/halo/b200_smoke_23/r1" and plan["sync_mount"] == base.VOLUME_ROOT
    assert plan["gpu_requested"] == "B200" and plan["image"] == base.VLLM_IMAGE
    assert smoke.smoke_shell_command("r1").endswith(
        "modal_b200_smoke_23.py run --plan /mnt/halo/b200_smoke_23/r1/inputs/plan.json "
        "--out-dir /tmp/b200_smoke_23_out --started-epoch $(date +%s)"
    )


@pytest.mark.parametrize("run_id", ["", "a/b", "..", "a b"])
def test_a_run_id_that_could_leave_the_run_directory_is_refused(run_id):
    with pytest.raises(ValueError, match="plain name"):
        smoke.remote_run_dir(run_id)


def test_targets_and_parts_outside_the_smoke_are_refused():
    assert smoke.require_targets([FALLBACK]) == [FALLBACK]
    for names in ([], [HYBRID, HYBRID], ["arm_b_mixed_w3w4_ple_int8"]):
        with pytest.raises(ValueError):
            smoke.require_targets(names)
    with pytest.raises(ValueError):
        smoke.require_parts(["bench"])
    with pytest.raises(ValueError):
        smoke.require_parts([])


def test_both_arm_b_targets_pack_the_arm_b_decoder_whose_digest_the_pack_checks():
    for name in ARM_B:
        assert not smoke.uses_trained_master(name) and smoke.verify_arguments(name) == []
        assert bench.DECODERS[bench.TARGETS[name].decoder].expected_sha256 == bench.c1.EXPECTED_ARM_B_DECODER_SHA256
        assert bench.DECODERS[bench.TARGETS[name].decoder].source == "arm_b_export"
    assert bench.TARGETS[HYBRID].ple == "int4" and bench.TARGETS[FALLBACK].ple == "int8"
    assert bench.DECODERS["arm_b_mixed"].kernels["gate_up_proj"] == HUMMING
    assert set(bench.DECODERS["arm_b_marlin"].kernels.values()) == {MARLIN}


def test_the_pack_command_verifies_each_target_before_a_volume_directory_that_must_not_exist():
    command = smoke.pack_shell_command(ARM_B)
    steps = command.split("; ")
    assert steps[0] == "set -euo pipefail"
    assert steps[1:3] == [f"test ! -e {smoke.packed_dir(name)}" for name in ARM_B]
    for name in ARM_B:
        work, packed = f"/tmp/b200_smoke_23/{name}", smoke.packed_dir(name)
        pack = steps.index(
            f"python3 -u /opt/edgethink/scripts/edgethink/deploy_bench_22f.py pack --config {name} "
            f"--source /mnt/halo/{c3.ARM_B_SNAPPED_BUCKET} --out-dir {work} --out {work}.pack_report.json"
        )
        verify = steps.index(
            f"python3 -u /opt/edgethink/scripts/edgethink/deploy_bench_22f.py verify-packed --config {name} "
            f"--model {work} --out {work}.verify_report.json"
        )
        size = steps.index(f"test $(stat -c %s {work}/model.safetensors) -eq {smoke.PACKED_BYTES[name]}")
        copy = steps.index(f"cp {work}/* {packed}/")
        check = steps.index(f"(cd {packed} && sha256sum -c {work}.SHA256SUMS)")
        assert pack < verify < size < copy < check
        assert steps[copy - 2 : copy] == [f"test ! -e {packed}", f"mkdir -p {packed}"]
    assert smoke.pack_shell_command([FALLBACK]).count(" pack --config ") == 1
    # An Arm B pack reads the snapped export alone: no overlay, no affine parameters, no digest of its own.
    for word in ("overlay", "--affine-params", "--expected-decoder-sha256", "HF_HUB_OFFLINE", "ln -s", "masters"):
        assert word not in command


def test_the_lead_candidate_is_packed_from_the_stock_snapshot_under_its_trained_master():
    decoder = bench.DECODERS[bench.TARGETS[QAT].decoder]
    assert smoke.uses_trained_master(QAT) and decoder.source == bench.H3_QAT_MASTER
    assert decoder.expected_sha256 is None and decoder.fixed_affine_sha256 == bench.CONV_W4_H3_AFFINE_PARAMS_SHA256
    assert smoke.AFFINE_PARAMS == AFFINE_ON_VOLUME and smoke.TRAINED_DECODER_SHA256 == TRAINED_SHA256
    assert smoke.verify_arguments(QAT) == [
        "--affine-params", AFFINE_ON_VOLUME, "--expected-decoder-sha256", TRAINED_SHA256,
    ]  # fmt: skip
    assert smoke.PACKED_BYTES[QAT] == 5914469108

    steps = smoke.pack_shell_command([QAT, HYBRID]).split("; ")
    scripts = "python3 -u /opt/edgethink/scripts/edgethink"
    work, packed, master = f"/tmp/b200_smoke_23/{QAT}", smoke.packed_dir(QAT), "/tmp/b200_smoke_23/h3_qat_master"
    snapshot = "/mnt/halo/hf/hub/models--google--gemma-4-E4B-it/snapshots/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
    order = [steps.index(step) for step in (
        f"test ! -e {packed}",
        f"mkdir -p {master}/train",
        f"ln -s /mnt/halo/masters/h3_qat_23/decoder_master.safetensors {master}/train/decoder_master.safetensors",
        f"cp /mnt/halo/b200_smoke_23/inputs_h3_qat_23/train_report.json {master}/train/train_report.json",
        f"ln -s {snapshot} {master}/stock",
        f"HF_HUB_OFFLINE=1 {scripts}/modal_b200_smoke_23.py overlay --train-dir {master}/train --work {master}",
        f"{scripts}/deploy_bench_22f.py pack --config {QAT} --source {master}/source "
        f"--affine-params {AFFINE_ON_VOLUME} --out-dir {work} --out {work}.pack_report.json",
        f"rm -rf {master}",
        f"{scripts}/deploy_bench_22f.py verify-packed --config {QAT} --model {work} "
        f"--affine-params {AFFINE_ON_VOLUME} --expected-decoder-sha256 {TRAINED_SHA256} "
        f"--out {work}.verify_report.json",
        f"test $(stat -c %s {work}/model.safetensors) -eq 5914469108",
        f"mkdir -p {packed}",
        f"cp {work}/* {packed}/",
        f"(cd {packed} && sha256sum -c {work}.SHA256SUMS)",
    )]  # fmt: skip
    assert order == sorted(order)
    # The Arm B target after it is packed as it is alone.
    alone = smoke.pack_shell_command([HYBRID]).split("; ")
    assert steps[steps.index(f"rm -rf {work}") + 1 :] == alone[2:]
    assert sum("overlay" in step for step in steps) == 1


def test_at_rtx_speed_the_cap_holds_the_lead_candidate_and_not_the_fallback():
    budget = smoke.smoke_budget(0.0, LISTED_USD_PER_HOUR)["timeout_s"] - smoke.SMOKE_OVERHEAD_SECONDS
    assert smoke.expected_parts(budget, smoke.TARGETS, smoke.PARTS) == {
        QAT: {"fetch": "RUNS", "probe": "RUNS", "parity": "RUNS"},
        HYBRID: {"fetch": "SKIPPED_BUDGET"},
        FALLBACK: {"fetch": "SKIPPED_BUDGET"},
    }
    assert smoke.expected_parts(budget, ARM_B, smoke.PARTS) == {
        HYBRID: {"fetch": "RUNS", "probe": "RUNS", "parity": "RUNS"},
        FALLBACK: {"fetch": "SKIPPED_BUDGET"},
    }
    assert smoke.expected_parts(budget, ARM_B, ("probe",)) == {
        HYBRID: {"fetch": "RUNS", "probe": "RUNS"},
        FALLBACK: {"fetch": "RUNS", "probe": "RUNS"},
    }
    assert smoke.expected_parts(200, [HYBRID], smoke.PARTS) == {HYBRID: {"fetch": "RUNS", "probe": "SKIPPED_BUDGET"}}


# ---------------------------------------------------------------------------
# Dry run and launch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ["pack", "smoke"])
def test_without_submit_nothing_is_checked_uploaded_or_started(stage, tmp_path, monkeypatch, capsys):
    class Untouchable:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"modal.{name} was used in a dry run")

    monkeypatch.setattr(smoke, "modal", Untouchable())
    monkeypatch.setattr(base, "require_profile", _refuse_to_launch)
    assert smoke.main([stage, *_launch_args(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert "# Dry run: nothing was" in printed
    summary = json.loads(printed[: printed.rindex("# Dry run")])
    assert summary["budget_gate"]["worst_case_gross_usd"] <= smoke.CAP_DOLLARS
    assert summary["run_id"] == "t1" and not (tmp_path / "logs").exists()
    if stage == "pack":
        assert summary["targets"] == [QAT] and list(summary["packed_dirs"]) == [QAT]
        assert summary["sandbox"] == {"cpu": runner.PACK_CPU, "memory_mb": smoke.OVERLAY_MEMORY_MB, "timeout_s": 1020}
        assert summary["command"] == smoke.pack_shell_command([QAT])
    if stage == "smoke":
        assert summary["plan"]["targets"] == list(smoke.TARGETS)
        assert summary["expected_at_rtx_speed"][QAT] == {"fetch": "RUNS", "probe": "RUNS", "parity": "RUNS"}
        assert summary["sandbox"] == {"gpu": "B200", "cpu": 4.0, "memory_mb": 32768, "timeout_s": 611}
        assert summary["expected_at_rtx_speed"][FALLBACK] == {"fetch": "SKIPPED_BUDGET"}
        assert summary["fetch"] == (
            "python -m modal volume get edgethink-runs b200_smoke_23/t1 artifacts/b200_smoke_23/"
        )


@pytest.mark.parametrize("stage", ["pack", "smoke"])
def test_a_launch_needs_the_confirmed_price_and_the_spend_so_far(stage, tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "launch_sandbox", _refuse_to_launch)
    monkeypatch.setattr(base, "require_profile", _refuse_to_launch)
    for given in (["--gross-spend-usd", "0"], ["--gpu-usd-per-hour", "7.5"]):
        with pytest.raises(SystemExit, match="--submit needs"):
            smoke.main([stage, *_launch_args(tmp_path, "--submit", *given)])


def test_a_dry_run_over_the_cap_is_refused_too(tmp_path):
    with pytest.raises(SystemExit, match="budget gate"):
        smoke.main(["smoke", *_launch_args(tmp_path, "--gpu-usd-per-hour", "7.5", "--timeout-seconds", "900")])


def _smoke_namespace(tmp_path: Path, log_dir: Path, **changes: Any) -> argparse.Namespace:
    options = {
        "targets": list(ARM_B), "parts": list(smoke.PARTS), "gross_spend_usd": 0.1, "gpu_usd_per_hour": 7.5,
        "timeout_seconds": None, "run_id": "t1", "log_dir": tmp_path / "logs", "frozen_log_dir": log_dir,
        "submit": True,
    }  # fmt: skip
    return argparse.Namespace(**{**options, **changes})


def test_a_submitted_smoke_uploads_the_frozen_requests_and_starts_one_capped_b200_sandbox(tmp_path, monkeypatch):
    log_dir = _frozen(tmp_path)
    monkeypatch.setattr(base, "require_profile", lambda: "the-profile")
    started: list[dict[str, Any]] = []

    def launch(command: str, **options: Any) -> dict[str, Any]:
        started.append({"command": command, **options})
        report = {"targets": [{"target": HYBRID, "verdict": "COMPLETED"}]}
        return {"returncode": 0, "reports": {"report.json": report}, "sandbox": "sb-1"}

    assert smoke.submit_smoke(_smoke_namespace(tmp_path, log_dir), launch) == 0
    (call,) = started
    gate = smoke.smoke_budget(0.1, 7.5)
    assert call["gpu"] == "B200" and call["timeout"] == gate["timeout_s"]
    assert 0.1 + call["timeout"] * smoke.smoke_usd_per_second(7.5) <= smoke.CAP_DOLLARS
    assert call["cpu"] == (4.0, 4.0) and call["memory"] == (32768, 32768)
    assert call["required"] == {f"checkpoints/packed_23e_{HYBRID}": "run `pack` first"}
    assert call["env"]["VLLM_ALLOW_INSECURE_SERIALIZATION"] == "1"
    assert call["command"] == smoke.smoke_shell_command("t1")
    uploads = call["uploads"]
    assert set(uploads) == {"b200_smoke_23/t1/inputs/requests_seed0.jsonl", "b200_smoke_23/t1/inputs/plan.json"}
    frozen = tmp_path / "seed0.jsonl"
    assert uploads["b200_smoke_23/t1/inputs/requests_seed0.jsonl"] == frozen.resolve()
    plan = json.loads(uploads["b200_smoke_23/t1/inputs/plan.json"].read_text(encoding="utf-8"))
    assert plan["requests_sha256"] == _sha256(frozen)
    assert plan["budget_seconds"] == gate["timeout_s"] - smoke.SMOKE_OVERHEAD_SECONDS
    saved = json.loads((tmp_path / "logs" / "modal_b200_smoke_t1.json").read_text(encoding="utf-8"))
    assert saved["modal_profile"] == "the-profile" and saved["sandbox"] == "sb-1"
    assert saved["reports"]["report.json"]["targets"][0]["verdict"] == "COMPLETED"

    def failed(command: str, **options: Any) -> dict[str, Any]:
        return {"returncode": 1, "reports": {}, "sandbox": "sb-2"}

    assert smoke.submit_smoke(_smoke_namespace(tmp_path, log_dir), failed) == 1

    # The lead candidate's verification reads the affine parameters its pack put on the Volume.
    started.clear()
    assert smoke.submit_smoke(_smoke_namespace(tmp_path, log_dir, targets=list(smoke.TARGETS)), launch) == 0
    assert started[0]["required"] == {
        f"checkpoints/packed_23e_{QAT}": "run `pack` first",
        f"b200_smoke_23/inputs_h3_qat_23/{wave_c.AFFINE_PARAMS_FILE}": "run `pack` first",
    }


def test_a_request_file_that_is_not_the_frozen_one_is_refused_before_any_launch(tmp_path, monkeypatch):
    log_dir = _frozen(tmp_path)
    assert smoke.frozen_requests(log_dir) == ((tmp_path / "seed0.jsonl").resolve(), _sha256(tmp_path / "seed0.jsonl"))
    with open(tmp_path / "seed0.jsonl", "a", encoding="utf-8") as handle:
        handle.write("\n")
    monkeypatch.setattr(base, "require_profile", _refuse_to_launch)
    with pytest.raises(SystemExit, match="is not the frozen file"):
        smoke.frozen_requests(log_dir)
    with pytest.raises(SystemExit, match="is not the frozen file"):
        smoke.submit_smoke(_smoke_namespace(tmp_path, log_dir), _refuse_to_launch)
    with pytest.raises(SystemExit, match="freeze"):
        smoke.frozen_requests(tmp_path / "no_manifests")


def test_a_submitted_pack_starts_a_cpu_sandbox_without_a_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "require_profile", lambda: "the-profile")
    started: list[dict[str, Any]] = []

    def launch(command: str, **options: Any) -> dict[str, Any]:
        started.append({"command": command, **options})
        return {"returncode": 0, "reports": {}}

    args = argparse.Namespace(
        targets=[HYBRID], gross_spend_usd=0.0, gpu_usd_per_hour=7.5, run_id="p1", log_dir=tmp_path / "logs",
        submit=True,
    )
    assert smoke.submit_pack(args, launch) == 0
    (call,) = started
    assert "gpu" not in call and call["uploads"] == {} and call["required"] == {}
    assert call["cpu"] == runner.PACK_CPU and call["memory"] == runner.PACK_MEMORY_MB
    assert call["timeout"] == runner.SWEEP_PACK_TIMEOUT_S[0] + runner.SWEEP_PACK_TIMEOUT_S[1]
    assert call["command"] == smoke.pack_shell_command([HYBRID])
    saved = json.loads((tmp_path / "logs" / "modal_b200_pack_p1.json").read_text(encoding="utf-8"))
    assert saved["source"] == {HYBRID: smoke.SOURCE_DIR} and saved["same_file_as_rtx"] == {HYBRID: None}


def _master_inputs(root: Path, monkeypatch: pytest.MonkeyPatch, **report: Any) -> tuple[Path, Path]:
    """A local affine parameters file the module takes for the published one, and a training record."""
    affine, train_report = root / "affine.safetensors", root / "train_report.json"
    affine.write_bytes(b"published scales and zero points")
    monkeypatch.setattr(bench, "CONV_W4_H3_AFFINE_PARAMS_SHA256", _sha256(affine))
    train_report.write_text(json.dumps({"passed": True, "final_snap_sha256": TRAINED_SHA256} | report), encoding="utf-8")
    return affine, train_report


def _pack_namespace(tmp_path: Path, **changes: Any) -> argparse.Namespace:
    options = {
        "targets": [QAT], "gross_spend_usd": 0.0, "gpu_usd_per_hour": 7.5, "run_id": "p2",
        "log_dir": tmp_path / "logs", "submit": True, "affine_params": None, "train_report": tmp_path / "missing.json",
    }  # fmt: skip
    return argparse.Namespace(**{**options, **changes})


def test_a_submitted_pack_of_the_lead_candidate_uploads_its_checked_inputs(tmp_path, monkeypatch, capsys):
    affine, train_report = _master_inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(base, "require_profile", lambda: "the-profile")
    started: list[dict[str, Any]] = []
    packed_sha = smoke.RTX_PACKED_SHA256[QAT]

    def launch(command: str, **options: Any) -> dict[str, Any]:
        started.append({"command": command, **options})
        return {"returncode": 0, "reports": {f"{QAT}.verify_report.json": {"model_safetensors_sha256": packed_sha}}}

    args = _pack_namespace(tmp_path, affine_params=affine, train_report=train_report)
    assert smoke.submit_pack(args, launch) == 0
    (call,) = started
    assert call["uploads"] == {
        f"b200_smoke_23/inputs_h3_qat_23/{wave_c.AFFINE_PARAMS_FILE}": affine,
        "b200_smoke_23/inputs_h3_qat_23/train_report.json": train_report,
    }
    assert list(call["required"]) == [
        "masters/h3_qat_23/decoder_master.safetensors",
        "hf/hub/models--google--gemma-4-E4B-it/snapshots/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    ]
    assert "gpu" not in call and "secrets" not in call and call["cpu"] == runner.PACK_CPU
    assert call["memory"] == smoke.OVERLAY_MEMORY_MB and call["timeout"] == 1020
    assert call["command"] == smoke.pack_shell_command([QAT])
    saved = json.loads((tmp_path / "logs" / "modal_b200_pack_p2.json").read_text(encoding="utf-8"))
    assert saved["same_file_as_rtx"] == {QAT: True}
    assert '{"same_file_as_rtx": {"h3_qat_ple_int4": true}}' in capsys.readouterr().out

    # A pack whose file is not the RTX one is reported as such and not failed for it.
    packed_sha = "f" * 64
    assert smoke.submit_pack(args, launch) == 0
    saved = json.loads((tmp_path / "logs" / "modal_b200_pack_p2.json").read_text(encoding="utf-8"))
    assert saved["same_file_as_rtx"] == {QAT: False}
    assert smoke.same_file_as_rtx(QAT, None) is None and smoke.same_file_as_rtx(HYBRID, "f" * 64) is None


def test_a_pack_of_the_lead_candidate_is_refused_before_any_launch_on_inputs_that_are_not_the_published_ones(
    tmp_path, monkeypatch
):
    affine, train_report = _master_inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(base, "require_profile", _refuse_to_launch)

    def refused(match: str, **changes: Any) -> None:
        options = {"affine_params": affine, "train_report": train_report, **changes}
        with pytest.raises(SystemExit, match=match):
            smoke.submit_pack(_pack_namespace(tmp_path, **options), _refuse_to_launch)

    refused("--submit needs --affine-params", affine_params=None)
    refused("--submit needs --affine-params", affine_params=tmp_path / "not_fetched.safetensors")
    refused(f"conv_w4_23/wave_c/calibration/{wave_c.AFFINE_PARAMS_FILE}", affine_params=None)
    refused("--train-report", train_report=tmp_path / "missing.json")
    other = tmp_path / "other.safetensors"
    other.write_bytes(b"another calibration")
    refused(f"has SHA-256 {_sha256(other)}", affine_params=other)
    for report in ({"passed": False}, {"final_snap_sha256": "0" * 64}):
        _master_inputs(tmp_path, monkeypatch, **report)
        refused("not the record of a passed training")
    # The real pinned digest is the one the pack and the verification check the Volume's copy against.
    monkeypatch.undo()
    assert bench.CONV_W4_H3_AFFINE_PARAMS_SHA256 == "3049efa31c09ab22df4f730dbdecd90fe020cbcb9cd14d419d2aab4e4f7784bc"
    with pytest.raises(SystemExit, match="has SHA-256"):
        smoke.verify_master_inputs(affine, train_report)


def test_the_overlay_reads_a_linked_snapshot_with_the_hub_off_and_checks_the_trained_digest(
    tmp_path, monkeypatch, capsys
):
    work, train_dir = tmp_path / "work", tmp_path / "train"
    args = argparse.Namespace(work=work, train_dir=train_dir)
    calls: list[tuple[Path, Path]] = []
    trained = {
        "final_snap_sha256": TRAINED_SHA256,
        "decoder_master": {"file": control.DECODER_MASTER, "tensors": 258, "bytes": 7780467752, "sha256": "c1" * 32},
    }

    def overlay_source(train: Path, target: Path) -> tuple[Path, dict[str, Any]]:
        calls.append((train, target))
        return target / "source", trained

    monkeypatch.setattr(control, "overlay_source", overlay_source)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE=1"):
        smoke.overlay(args)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="holds no stock weights"):
        smoke.overlay(args)
    assert calls == []
    (work / "stock").mkdir(parents=True)
    (work / "stock" / "model-00001-of-00002.safetensors").write_bytes(b"stock")
    assert smoke.main(["overlay", "--train-dir", str(train_dir), "--work", str(work)]) == 0
    assert calls == [(train_dir, work)]
    report = runner.marked_reports(capsys.readouterr().out.splitlines())["overlay_report.json"]
    assert report["sha256"] == "c1" * 32 and report["trained_snap_sha256"] == TRAINED_SHA256
    assert report["source"] == str(work / "source") and report["stock"] == str((work / "stock").resolve())
    trained["final_snap_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="not on 441ddfb2"):
        smoke.overlay(args)


class FakeModal:
    """The part of the Modal client ``launch_sandbox`` uses, recording what it is asked for."""

    class exception:  # noqa: N801 - the client's module name
        class SandboxTimeoutError(Exception):
            pass

    def __init__(self, on_volume: Sequence[str], printed: Sequence[str], times_out: bool = False) -> None:
        self.events: list[tuple[str, Any]] = []
        fake = self

        class Entry:
            def __init__(self, path: str) -> None:
                self.path = path

        class Batch:
            def __enter__(self) -> "Batch":
                return self

            def __exit__(self, *exc: Any) -> None:
                fake.events.append(("uploaded", None))

            def put_file(self, local: str, remote: str) -> None:
                fake.events.append(("put", (Path(local).name, remote)))

        class Volume:
            @staticmethod
            def from_name(name: str, **options: Any) -> "Volume":
                fake.events.append(("volume", (name, options)))
                return Volume()

            def listdir(self, parent: str) -> list[Entry]:
                return [Entry(path) for path in on_volume if path.startswith(f"{parent}/")]

            def batch_upload(self, force: bool = False) -> Batch:
                return Batch()

        class Image:
            @staticmethod
            def from_registry(tag: str) -> "Image":
                fake.events.append(("image", tag))
                return Image()

            def entrypoint(self, command: list[str]) -> "Image":
                return self

            def add_local_dir(self, local: str, remote_path: str, ignore: Sequence[str]) -> "Image":
                fake.events.append(("checkout", (remote_path, tuple(ignore))))
                return self

        class App:
            @staticmethod
            def lookup(name: str, create_if_missing: bool = False) -> str:
                return name

        class Running:
            object_id, stdout, stderr, returncode = "sb-fake", [f"{line}\n" for line in printed], ["warn\n"], 0

            def wait(self, raise_on_termination: bool = True) -> None:
                if times_out:
                    Running.returncode = 124
                    raise FakeModal.exception.SandboxTimeoutError()

        class Sandbox:
            @staticmethod
            def create(*command: str, **options: Any) -> Running:
                fake.events.append(("sandbox", (command, options)))
                return Running()

        self.Volume, self.Image, self.App, self.Sandbox = Volume, Image, App, Sandbox


def test_the_launcher_refuses_a_target_that_is_not_packed_before_it_uploads_or_starts(tmp_path, monkeypatch):
    fake = FakeModal(on_volume=["checkpoints/packed_22f_other"], printed=[])
    monkeypatch.setattr(smoke, "modal", fake)
    with pytest.raises(SystemExit, match=f"checkpoints/packed_23e_{HYBRID} is not on the Volume .*: run `pack` first"):
        smoke.launch_sandbox(
            "true", uploads={"a/plan.json": tmp_path / "plan.json"},
            required={"checkpoints/packed_22f_other": "kept", f"checkpoints/packed_23e_{HYBRID}": "run `pack` first"},
            gpu="B200", timeout=500,
        )  # fmt: skip
    assert [event for event, _ in fake.events] == ["volume"]
    monkeypatch.setattr(smoke, "modal", None)
    with pytest.raises(SystemExit, match="not installed"):
        smoke.launch_sandbox("true", uploads={}, timeout=500)


@pytest.mark.parametrize("times_out", [False, True])
def test_the_launcher_runs_the_unmodified_image_and_keeps_the_last_report_of_a_timed_out_sandbox(
    times_out, tmp_path, monkeypatch, capsys
):
    printed = [
        "server ready",
        f'{runner.REPORT_MARKER}report.json {{"targets": []}}',
        f'{runner.REPORT_MARKER}report.json {{"targets": [{{"target": "{HYBRID}", "verdict": "COMPLETED"}}]}}',
    ]
    fake = FakeModal(on_volume=[f"checkpoints/packed_23e_{HYBRID}"], printed=printed, times_out=times_out)
    monkeypatch.setattr(smoke, "modal", fake)
    result = smoke.launch_sandbox(
        "the command", uploads={"runs/x/inputs/plan.json": tmp_path / "plan.json"},
        required={f"checkpoints/packed_23e_{HYBRID}": "run `pack` first"}, gpu="B200", timeout=500,
    )  # fmt: skip
    events = dict(fake.events)
    assert [event for event, _ in fake.events] == ["volume", "put", "uploaded", "image", "checkout", "sandbox"]
    assert events["volume"] == (base.VOLUME_NAME, {"create_if_missing": False, "version": 2})
    assert events["put"] == ("plan.json", "/runs/x/inputs/plan.json")
    assert events["image"] == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    assert events["checkout"][0] == base.REMOTE_REPO
    assert {"logs", "artifacts", "reference"} <= set(events["checkout"][1])
    command, options = events["sandbox"]
    assert command == ("bash", "-lc", "the command")
    assert options["gpu"] == "B200" and options["timeout"] == 500 and options["app"] == smoke.APP_NAME
    assert list(options["volumes"]) == [base.VOLUME_ROOT]
    assert result["timed_out"] is times_out and result["returncode"] == (124 if times_out else 0)
    assert result["reports"]["report.json"]["targets"][0]["verdict"] == "COMPLETED"
    assert result["sandbox"] == "sb-fake" and result["stderr_tail"] == ["warn"]
    shown = capsys.readouterr().out
    assert "server ready" in shown and runner.REPORT_MARKER not in shown


# ---------------------------------------------------------------------------
# Inside the Sandbox
# ---------------------------------------------------------------------------


def test_the_report_holds_every_part_of_every_target_and_is_printed_behind_the_marker(tmp_path, monkeypatch, capsys):
    box = Sandbox(tmp_path, monkeypatch)
    code, report = box.run()
    assert code == 0
    assert [part for part, _ in box.children.calls] == [
        "gpu-facts", "verify-packed", "serve-probe", "parity-probe", "verify-packed", "serve-probe", "parity-probe",
    ]  # fmt: skip
    assert {"smoke", "run_id", "gpu_requested", "image", "parts", "budget_seconds", "started_utc", "ended_utc",
            "elapsed_seconds", "gpu_facts", "targets", "tmp_cleaned"} <= set(report)  # fmt: skip
    assert report["gpu_facts"]["compute_capability"] == [10, 0] and report["tmp_cleaned"] is True
    assert [record["target"] for record in report["targets"]] == [HYBRID, FALLBACK]
    for record in report["targets"]:
        assert record["verdict"] == "COMPLETED"
        assert record["parts"] == {"fetch": "OK", "probe": "OK", "parity": "OK"}
        assert record["packed"]["passed"] is True
        assert record["packed"]["verify"]["model_safetensors_bytes"] == smoke.PACKED_BYTES[record["target"]]
        assert record["parity_probe"] == {
            "returncode": 0, "seconds": 1.0, "prompts": 16, "load_seconds": 150.0, "has_non_finite_logprob": False,
        }  # fmt: skip
        assert record["serve_probe"]["served"]["parity"] == f"1 records in {record['target']}.json"
    hybrid = report["targets"][0]["checks"]
    assert hybrid["passed"] and hybrid["load_ok"] and hybrid["dispatch_ok"] and hybrid["finite_ok"]
    assert hybrid["decoder_kernels"] == hybrid["expected_decoder_kernels"] == {
        "gate_up_proj": HUMMING, "down_proj": MARLIN, "qkv_proj": MARLIN, "o_proj": MARLIN,
    }  # fmt: skip
    assert hybrid["ple_quant_method"] == "CompressedTensorsEmbeddingWNA16Int" and hybrid["ple_dispatch_ok"]
    assert hybrid["generated_tokens"] == 30456 and hybrid["weights_gib"] == 5.88
    assert hybrid["peak_cuda_allocated_gib"] == 151.2 and hybrid["batch32_tokens_per_second"] == 1500.0
    assert hybrid["c1_median_ms_per_token"] == 4.1
    assert set(report["targets"][1]["checks"]["decoder_kernels"].values()) == {MARLIN}
    published = Path(box.plan["publish_dir"])
    assert {f"{HYBRID}.parity.json", f"{HYBRID}.json", f"{FALLBACK}.parity.json", "gpu_facts.json"} <= {
        path.name for path in published.iterdir()
    }
    printed = runner.marked_reports(capsys.readouterr().out.splitlines())
    assert printed["report.json"] == report
    assert not (tmp_path / "work").exists()


def test_the_lead_candidate_is_verified_on_its_published_grid_against_the_trained_digest(tmp_path, monkeypatch):
    box = Sandbox(tmp_path, monkeypatch, smoke.TARGETS)
    code, report = box.run()
    assert code == 0 and [record["target"] for record in report["targets"]] == [QAT, HYBRID, FALLBACK]
    lead = report["targets"][0]
    assert lead["verdict"] == "COMPLETED" and lead["parts"] == {"fetch": "OK", "probe": "OK", "parity": "OK"}
    assert lead["packed"]["expected_model_safetensors_bytes"] == 5914469108
    assert lead["checks"]["decoder_kernels"] == {
        "gate_up_proj": HUMMING, "down_proj": MARLIN, "qkv_proj": MARLIN, "o_proj": MARLIN,
    }  # fmt: skip
    # The stand-in packed file is not the RTX one, which the record says without failing the target.
    assert lead["packed"]["same_file_as_rtx"] is False and lead["packed"]["passed"] is True
    assert report["targets"][1]["packed"]["same_file_as_rtx"] is None

    box.children.commands.clear()
    verdict, record = box.run_target(QAT, lambda: 1000.0)
    verify = box.children.commands["verify-packed"]
    model = verify[verify.index("--model") + 1]
    assert verify[verify.index("verify-packed") + 1 :] == [
        "--config", QAT, "--model", model, "--affine-params", AFFINE_ON_VOLUME,
        "--expected-decoder-sha256", TRAINED_SHA256, "--out", str(box.out / f"{QAT}_verify.json"),
    ]  # fmt: skip
    assert "--affine-params" not in box.children.commands["serve-probe"]
    monkeypatch.setitem(smoke.RTX_PACKED_SHA256, QAT, box.children.packed_sha[QAT])
    assert box.run_target(QAT, lambda: 1000.0)[1]["packed"]["same_file_as_rtx"] is True

    box.children.commands.clear()
    box.run_target(HYBRID, lambda: 1000.0)
    verify = box.children.commands["verify-packed"]
    assert verify[verify.index("verify-packed") + 1 :] == [
        "--config", HYBRID, "--model", verify[verify.index("--model") + 1], "--out",
        str(box.out / f"{HYBRID}_verify.json"),
    ]  # fmt: skip

    monkeypatch.setitem(smoke.PACKED_BYTES, QAT, smoke.PACKED_BYTES[QAT] + 1)
    assert box.run_target(QAT, lambda: 1000.0)[0] == "FAILED_AT_VERIFY"


def test_a_part_is_skipped_when_less_than_its_reserve_is_left(tmp_path, monkeypatch):
    box = Sandbox(tmp_path, monkeypatch)
    reserve = smoke.PART_RESERVE_SECONDS
    assert reserve == {"fetch": 150, "probe": 240, "parity": 150}

    verdict, record = box.run_target(HYBRID, lambda: reserve["fetch"] - 1)
    assert verdict == "SKIPPED_BUDGET" and record["parts"] == {"fetch": "SKIPPED_BUDGET"}
    assert box.children.calls == []

    verdict, record = box.run_target(HYBRID, lambda: reserve["probe"] - 1)
    assert verdict == "SKIPPED_BUDGET" and record["parts"] == {"fetch": "OK", "probe": "SKIPPED_BUDGET"}
    assert [part for part, _ in box.children.calls] == ["verify-packed"]

    box.children.calls.clear()
    left = iter([reserve["fetch"], 400.0, reserve["probe"], 300.0, reserve["parity"] - 1])
    verdict, record = box.run_target(HYBRID, lambda: next(left))
    assert verdict == "SKIPPED_BUDGET"
    assert record["parts"] == {"fetch": "OK", "probe": "OK", "parity": "SKIPPED_BUDGET"}
    assert record["checks"]["passed"] and "parity_probe" not in record
    # A child gets what is left of the budget, less a margin, when that is under its own limit.
    assert box.children.calls == [
        ("verify-packed", bench.FETCH_PACKED_TIMEOUT_SECONDS),
        ("serve-probe", 300 - smoke.CHILD_MARGIN_SECONDS),
    ]


def test_the_budget_left_after_the_lead_candidate_decides_the_fallback(tmp_path, monkeypatch):
    box = Sandbox(tmp_path, monkeypatch)
    box.plan["budget_seconds"] = 1000
    code, report = box.run(used=1000 - smoke.PART_RESERVE_SECONDS["fetch"] + 1)
    assert code == 1
    assert [record["verdict"] for record in report["targets"]] == ["SKIPPED_BUDGET", "SKIPPED_BUDGET"]
    assert [part for part, _ in box.children.calls] == ["gpu-facts"]
    assert report["gpu_facts"]["device_name"] == "NVIDIA B200"


def test_another_dispatch_than_expected_is_reported_and_the_parity_record_still_made(tmp_path, monkeypatch):
    box = Sandbox(tmp_path, monkeypatch, [HYBRID])
    all_humming = dict.fromkeys(("gate_up_proj", "down_proj", "qkv_proj", "o_proj"), HUMMING)
    box.children.bodies[HYBRID] = _probe_body(all_humming, bench.expected_kernel_histogram("arm_b_affine_w3"))
    code, report = box.run()
    (record,) = report["targets"]
    assert code == 1 and record["verdict"] == "PROBE_DISPATCH_DIFFERS"
    assert record["parts"] == {"fetch": "OK", "probe": "DISPATCH_DIFFERS", "parity": "OK"}
    checks = record["checks"]
    assert checks["load_ok"] and not checks["dispatch_ok"] and not checks["passed"]
    assert not checks["decoder_kernel_ok"] and not checks["histogram_ok"]
    assert checks["decoder_kernels"]["down_proj"] == HUMMING != checks["expected_decoder_kernels"]["down_proj"]
    assert record["parity_probe"]["has_non_finite_logprob"] is False


def test_a_probe_that_does_not_load_or_generate_fails_the_target(tmp_path, monkeypatch):
    box = Sandbox(tmp_path, monkeypatch, [HYBRID])
    silent = _expected_body(HYBRID)
    silent["single_request_latency"]["records"], silent["throughput"]["completion_tokens"] = [], 0
    box.children.bodies[HYBRID] = silent
    verdict, record = box.run_target(HYBRID, lambda: 1000.0)
    assert verdict == "PROBE_GENERATION_FAILED" and record["checks"]["generated_tokens"] == 0
    nan = _expected_body(HYBRID) | {"has_non_finite_logprob": True}
    box.children.bodies[HYBRID] = nan
    verdict, record = box.run_target(HYBRID, lambda: 1000.0)
    assert verdict == "PROBE_GENERATION_FAILED" and record["checks"]["finite_ok"] is False

    def crashed(command: Sequence[str], log: Path, timeout: int) -> dict[str, Any]:
        result = box.children(command, log, timeout)
        if "serve-probe" not in command:
            return result
        Path(command[command.index("--out") + 1]).unlink()
        return {**result, "returncode": 1, "tail": ["CUDA error: no kernel image is available"]}

    monkeypatch.setattr(c3, "_child", crashed)
    box.children.calls.clear()
    verdict, record = box.run_target(HYBRID, lambda: 1000.0)
    assert verdict == "FAILED_AT_LOAD" and record["parts"] == {"fetch": "OK", "probe": "FAILED_AT_LOAD"}
    assert record["serve_probe"]["tail"] == ["CUDA error: no kernel image is available"]
    assert "parity-probe" not in [part for part, _ in box.children.calls]


def test_a_packed_file_that_is_not_the_one_packed_is_not_served(tmp_path, monkeypatch):
    box = Sandbox(tmp_path, monkeypatch)
    box.children.packed_sha[HYBRID] = "f" * 64
    verdict, record = box.run_target(HYBRID, lambda: 1000.0)
    assert verdict == "FAILED_AT_VERIFY" and record["parts"] == {"fetch": "FAILED"}
    assert record["packed"]["passed"] is False
    assert [part for part, _ in box.children.calls] == ["verify-packed"]

    monkeypatch.setitem(smoke.PACKED_BYTES, FALLBACK, smoke.PACKED_BYTES[FALLBACK] + 1)
    assert box.run_target(FALLBACK, lambda: 1000.0)[0] == "FAILED_AT_VERIFY"

    Path(box.plan["packed"][FALLBACK], "model.safetensors").unlink()
    box.children.calls.clear()
    verdict, record = box.run_target(FALLBACK, lambda: 1000.0)
    assert verdict == "NOT_PACKED" and record["parts"] == {"fetch": "NOT_PACKED"} and box.children.calls == []


def test_requests_that_are_not_the_plans_stop_the_smoke_with_the_reason_in_the_report(tmp_path, monkeypatch):
    box = Sandbox(tmp_path, monkeypatch)
    box.plan["requests_sha256"] = "0" * 64
    code, report = box.run()
    assert code == 1 and report["targets"] == [] and box.children.calls == []
    assert "the frozen seed-0 request file SHA-256 mismatch" in report["error"]
    assert report["ended_utc"] and report["tmp_cleaned"] is True


def test_the_digest_of_a_packed_file_is_read_from_its_sha256sums(tmp_path):
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{'a' * 64}  config.json\n{'b' * 64} *model.safetensors\n", encoding="utf-8")
    assert smoke.listed_sha256(sums, "model.safetensors") == "b" * 64
    assert smoke.listed_sha256(sums, "tokenizer.json") is None
    assert smoke.listed_sha256(tmp_path / "missing", "model.safetensors") is None


# ---------------------------------------------------------------------------
# Workstation contrast
# ---------------------------------------------------------------------------


def _parity_record(second_logprob: float = -0.5, greedy: Sequence[int] = (7, 8)) -> dict[str, Any]:
    rows = [{
        "id": "dev_math::0",
        "prompt_token_ids": [1, 2, 3],
        "prompt_logprobs": [{"2": -0.25, "9": -3.0}, {"3": second_logprob, "9": -1.0}],
        "greedy_token_ids": list(greedy),
        "greedy_logprobs": [{str(token): -0.125, "9": -4.0} for token in greedy],
    }]  # fmt: skip
    return {"has_non_finite_logprob": False, "batch_size": 1, "temperature": 0.0, "parity": rows}


def _write(path: Path, body: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_compare_holds_a_b200_record_against_the_rtx_one_and_says_when_it_is_another_ple(tmp_path, capsys):
    b200, rtx = tmp_path / "b200", tmp_path / "rtx"
    _write(b200 / f"{HYBRID}.parity.json", _parity_record(second_logprob=-1.5))
    _write(b200 / f"{FALLBACK}.parity.json", _parity_record())
    _write(rtx / "arm_b_mixed_w3w4_ple_int8.parity.json", _parity_record())
    _write(rtx / f"{FALLBACK}.parity.json", _parity_record())
    _write(b200 / f"{HYBRID}.json", _parity_record(greedy=(7, 6)))
    rtx_probe = _write(tmp_path / "rtx_probe.json", _parity_record())
    arguments = ["compare", "--b200-dir", str(b200), "--rtx-parity-dir", str(rtx), "--rtx-probe",
                 f"{HYBRID}={rtx_probe}"]  # fmt: skip

    assert smoke.main(arguments) == 0
    lead, hybrid, fallback = json.loads((b200 / "rtx_contrast.json").read_text(encoding="utf-8"))["targets"]
    assert lead == {"target": QAT}
    record = hybrid["parity_probe"]
    assert record["like_with_like"] is False and record["reference"].endswith("arm_b_mixed_w3w4_ple_int8.parity.json")
    # The second prompt position's top token moves from 3 to 9: 3 of 4 aligned positions agree.
    assert record["aligned_positions"] == 4 and record["top1_agreement"] == 0.75
    assert record["mean_abs_logprob_difference_on_reference_top1"] == pytest.approx(0.25)
    assert fallback["parity_probe"]["like_with_like"] is True
    assert fallback["parity_probe"]["top1_agreement"] == 1.0
    assert fallback["parity_probe"]["mean_abs_logprob_difference_on_reference_top1"] == 0.0
    assert "serve_probe_parity" not in fallback
    # The serve-probe contrast counts the prompt positions alone once the greedy continuations differ.
    probe = hybrid["serve_probe_parity"]
    assert probe["like_with_like"] is True and probe["positions"] == 2 and probe["top1_agreement"] == 1.0
    assert probe["same_greedy_continuation"] == 0
    printed = capsys.readouterr().out
    other_ple = "parity-probe against another PLE precision (not like with like): top-1 agreement 0.7500"
    assert f"{HYBRID} {other_ple}" in printed
    assert f"{FALLBACK} parity-probe against the same target: top-1 agreement 1.0000" in printed
    assert "mean abs log-prob difference 0.2500" in printed

    # The target's own RTX record, once one exists, replaces the stand-in.
    _write(rtx / f"{HYBRID}.parity.json", _parity_record(second_logprob=-1.5))
    assert smoke.main([*arguments, "--out", str(tmp_path / "again.json")]) == 0
    own = json.loads((tmp_path / "again.json").read_text(encoding="utf-8"))["targets"][1]["parity_probe"]
    assert own["like_with_like"] is True and own["top1_agreement"] == 1.0


def test_compare_holds_the_lead_candidates_probe_against_its_own_rtx_serve_probe(tmp_path, monkeypatch, capsys):
    assert smoke.RTX_PROBES[QAT] == (
        REPO_ROOT / "artifacts" / "h3_qat_23" / "deploy" / f"eval__{QAT}" / f"{QAT}.json"
    )
    assert smoke.RTX_PROBES[HYBRID] == REPO_ROOT / "logs" / "22f" / "bench" / "hybrid_int4" / f"{HYBRID}.json"
    b200, rtx = tmp_path / "b200", tmp_path / "rtx"
    rtx.mkdir()
    _write(b200 / f"{QAT}.json", _parity_record())
    _write(b200 / f"{QAT}.parity.json", _parity_record())
    monkeypatch.setitem(smoke.RTX_PROBES, QAT, _write(tmp_path / "rtx_probe" / f"{QAT}.json", _parity_record()))
    monkeypatch.setitem(smoke.RTX_PROBES, HYBRID, tmp_path / "absent.json")
    assert smoke.main(["compare", "--b200-dir", str(b200), "--rtx-parity-dir", str(rtx)]) == 0
    lead = json.loads((b200 / "rtx_contrast.json").read_text(encoding="utf-8"))["targets"][0]
    # No RTX parity record of this target and no stand-in: the serve-probe is what is compared.
    assert "parity_probe" not in lead
    assert lead["serve_probe_parity"]["like_with_like"] is True and lead["serve_probe_parity"]["top1_agreement"] == 1.0
    assert lead["serve_probe_parity"]["reference"].endswith(f"{QAT}.json")
    assert f"{QAT} serve-probe against the same target: top-1 agreement 1.0000" in capsys.readouterr().out


def test_compare_fails_when_no_record_has_a_counterpart_and_on_other_prompts(tmp_path):
    b200, rtx = tmp_path / "b200", tmp_path / "rtx"
    b200.mkdir()
    rtx.mkdir()
    arguments = ["compare", "--b200-dir", str(b200), "--rtx-parity-dir", str(rtx)]
    assert smoke.main(arguments) == 1
    other = _parity_record()
    other["parity"][0]["prompt_token_ids"] = [1, 2, 4]
    _write(b200 / f"{FALLBACK}.parity.json", other)
    _write(rtx / f"{FALLBACK}.parity.json", _parity_record())
    with pytest.raises(ValueError, match="differ in prompt or order"):
        smoke.main(arguments)
