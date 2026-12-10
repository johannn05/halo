"""CPU tests of the activation-weighted calibration job on Hugging Face Jobs.

No job is submitted, no model is loaded and nothing is snapped: the ``hf`` CLI and the commands a job runs are
stand-ins that record what they were asked and leave the files each step writes.
"""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("transformers")

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import activation_moments as moments_module  # noqa: E402
import hf_jobs_act_calibration as cal  # noqa: E402
import hf_jobs_snap_sweep as sweep  # noqa: E402
import snap_by_kind as snap_module  # noqa: E402
import teacher_kl_probe as probe_module  # noqa: E402

BUCKET = "someone/edgethink-runs"
JOB_ID = "f" * 24
CONFIG = sweep.load_config()
PROBED = [
    "stock_w3_ptq_g32", "stock_w3_mse_g32", "stock_w3_act_g32", "stock_w4_attn_down", "stock_w4_attn_down_mse",
    "stock_w4_attn_down_act",
]  # fmt: skip
SERVED = ["stock_w3_act_g32", "stock_w4_attn_down_act"]
SEARCHED = ["stock_w3_mse_g32", "stock_w3_act_g32", "stock_w4_attn_down_mse", "stock_w4_attn_down_act"]


class FakeHF:
    """Stands in for the `hf` CLI: records every command and answers a job that runs and completes."""

    def __init__(self, *, private=True, stages=("RUNNING", "COMPLETED"), summary=None):
        self.calls: list[list[str]] = []
        self.private, self.stages, self.summary = private, list(stages), summary

    def __call__(self, command):
        command = list(command)
        self.calls.append(command)
        verb, out = " ".join(command[1:3]), ""
        if verb == "buckets info":
            out = json.dumps({"id": command[3], "private": self.private})
        elif verb == "buckets cp" and command[3].startswith("hf://"):
            if command[3].endswith("summary.json") and self.summary is None:
                return types.SimpleNamespace(returncode=1, stdout="", stderr="404")
            text = json.dumps(self.summary) if command[3].endswith("/summary.json") else "a line\n"
            Path(command[4]).write_text(text, encoding="utf-8")
        elif verb == "jobs run":
            out = json.dumps({"id": JOB_ID})
        elif verb == "jobs inspect":
            stage = self.stages.pop(0) if len(self.stages) > 1 else self.stages[0]
            record = {"id": JOB_ID, "status": {"stage": stage}, "flavor": "rtx-pro-6000",
                      "durations": {"running_secs": 3600}}  # fmt: skip
            out = json.dumps(record)
        elif verb == "jobs logs":
            out = "the job's log\n"
        elif verb == "jobs ls":
            out = "[]"
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")

    def verbs(self):
        return [" ".join(command[1:3]) for command in self.calls]


def _plan(job="act_full"):
    return cal.build_plan(CONFIG, job, sanity=[{"id": "s"}], concurrency=8)


def test_the_two_new_variants_differ_from_their_mse_twins_only_in_the_calibration():
    variants = {variant["name"]: variant for variant in _plan()["variants"]}
    assert list(variants) == PROBED
    uniform, mixed = variants["stock_w3_act_g32"], variants["stock_w4_attn_down_act"]
    assert {**uniform, "name": "stock_w3_mse_g32", "calibration": "mse"} == variants["stock_w3_mse_g32"]
    assert (uniform["bits"], uniform["group_size"], uniform["calibration"]) == ({}, 32, "act")
    assert uniform["calibration_by_kind"] == {}
    clipped = {"gate_proj": "mse", "up_proj": "mse"}
    assert {**mixed, "name": "stock_w4_attn_down_mse", "calibration_by_kind": clipped} == (
        variants["stock_w4_attn_down_mse"]
    )
    assert (mixed["bits"], mixed["group_size"], mixed["calibration"]) == ({"attention": 4, "down_proj": 4}, 64, "rtn")
    assert mixed["calibration_by_kind"] == {"gate_proj": "act", "up_proj": "act"}  # W4 keeps its absmax scales
    assert [cal.searches(variants[name]) for name in PROBED] == [False, True, True, False, True, True]


def test_a_plan_snaps_and_probes_its_variants_on_the_stock_model_and_serves_some_of_them():
    plan = _plan()
    assert (plan["remote_dir"], plan["sweep_remote_dir"]) == ("calibration/act_full", "gate4_mixed_sweep")
    assert plan["serve"] == SERVED and plan["default_bits"] == 3 and plan["concurrency"] == 8
    assert plan["suites"] == ["mmlu_pro_non_math", "dev_math"] and plan["sanity"] == [{"id": "s"}]
    assert plan["sources"] == {"stock": CONFIG["sources"]["stock"]}
    assert (plan["calibration_rows"], plan["probe_rows"], plan["requests"]) == (
        "/tmp/act/calibration_rows.jsonl", "/tmp/act/probe_rows.jsonl", "/tmp/act/requests.jsonl",
    )  # fmt: skip
    assert cal.calibration_files(plan) == [
        "activation_moments.safetensors", *(f"{name}.clip_factors.safetensors" for name in SEARCHED),
    ]  # fmt: skip
    assert cal.report_files(plan) == [
        "activation_moments.safetensors", "moments_report.json", *(f"{name}.snap_report.json" for name in PROBED),
        "probe_kl.json", "checksums.json", "summary.json",
    ]  # fmt: skip
    sanity = _plan("act_sanity")
    assert [variant["name"] for variant in sanity["variants"]] == ["stock_w4_attn_down_act"] and sanity["serve"] == []
    assert sanity["remote_dir"] == "calibration/act_sanity"


def test_a_plan_is_refused_for_what_a_calibration_job_cannot_do():
    def changed(**jobs):
        return {**json.loads(json.dumps(CONFIG)), "calibration_jobs": jobs}

    with pytest.raises(ValueError, match="'sweep1' is not a calibration job; known: .'act_full', 'act_sanity'."):
        cal.build_plan(CONFIG, "sweep1", sanity=[], concurrency=8)
    cases = (
        ({"probe": ["runC_master_bf16"], "serve": []}, "serve master weights as they are"),
        ({"probe": ["stock_w3_act_g32", "runC_w4_attn"], "serve": []}, "one source is calibrated"),
        ({"probe": ["stock_w3_act_g32"], "serve": ["stock_w3_mse_g32"]}, "serves .'stock_w3_mse_g32'., which it does"),
        ({"probe": ["stock_w4_ptq_g64_ifeval_bfcl"], "serve": ["stock_w4_ptq_g64_ifeval_bfcl"]},
         "serves variants of the suites .'ifeval', 'bfcl_tool_use'., not the configuration's"),
        ({"probe": ["stock_w9"], "serve": []}, "stock_w9"),
    )  # fmt: skip
    for spec, message in cases:
        with pytest.raises(ValueError, match=message):
            cal.build_plan(changed(job=spec), "job", sanity=[], concurrency=8)


def test_a_sweep_job_refuses_a_variant_calibrated_on_activation_moments():
    for name in SERVED:
        config = json.loads(json.dumps(CONFIG))
        config["jobs"]["stock_attn_down_mse"] = [name]
        with pytest.raises(ValueError, match=f"variant {name} is calibrated on activation moments"):
            sweep.build_plan(config, "stock_attn_down_mse", sanity=[], concurrency=8)
        planned = sweep.build_plan(config, "stock_attn_down_mse", sanity=[], concurrency=8, activation_moments=True)
        assert [variant["name"] for variant in planned["variants"]] == [name]
    in_sweep_jobs = {name for job in CONFIG["jobs"].values() for name in job}
    assert not in_sweep_jobs & set(SERVED)


def test_the_job_command_mounts_only_the_bucket_and_never_names_a_namespace():
    command = cal.job_command(bucket=BUCKET, job="act_full", flavor="rtx-pro-6000", timeout="80m")
    assert command[:4] == ["hf", "jobs", "run", "--dry-run"] and "--namespace" not in command
    assert command[command.index("--name") + 1] == "edgethink-cal-act_full"
    assert command[command.index("--flavor") + 1] == "rtx-pro-6000"
    assert [command[i + 1] for i, part in enumerate(command) if part == "-v"] == [f"hf://buckets/{BUCKET}:/outputs"]
    assert command[command.index("--secrets") + 1] == "HF_TOKEN"  # a name, never a value
    assert cal.jobs.VLLM_IMAGE in command
    shell = command[-1]
    inputs = "/outputs/calibration/act_full/_inputs"
    assert f"tar -xzf {inputs}/edgethink_checkout.tar.gz -C /tmp/edgethink" in shell
    assert (
        f"cp {inputs}/calibration_rows.jsonl {inputs}/probe_rows.jsonl {inputs}/requests.jsonl {inputs}/plan.json "
        "/tmp/act/"
    ) in shell
    runner = "/tmp/edgethink/scripts/edgethink/hf_jobs_act_calibration.py"
    assert shell.endswith(f"python3 {runner} --in-job /tmp/act/plan.json")
    assert "reference" not in shell and "MATH-500" not in shell
    assert cal.job_command(bucket=BUCKET, job="act_full", flavor="rtx-pro-6000", timeout="2h", submit=True)[3] == (
        "--detach"
    )
    with pytest.raises(ValueError, match="two-hour limit"):
        cal.job_command(bucket=BUCKET, job="act_full", flavor="rtx-pro-6000", timeout="121m")


def _job(tmp_path, job="act_full", *, fail=None, free=10**12, skip_factors=None):
    """Run a job's plan with stand-ins that leave the files each step writes. ``fail`` names a step."""
    calls: list[list[str]] = []
    snapped, work, mount = tmp_path / "snapped", tmp_path / "work", tmp_path / "outputs"
    seen: dict[str, object] = {}

    def run(command):
        command = list(command)
        calls.append(command)
        script = Path(command[1]).name
        if script == "activation_moments.py":
            out = Path(command[command.index("--out") + 1])
            (out / "activation_moments.safetensors").write_bytes(b"moments")
            (out / "moments_report.json").write_text("{}", encoding="utf-8")
            return int(fail == "moments")
        if script == "snap_by_kind.py":
            out = Path(command[command.index("--out") + 1])
            out.mkdir(parents=True)
            (out / "snap_report.json").write_text(json.dumps({"variant": out.name}), encoding="utf-8")
            if "--clip-factors-out" in command and out.name != skip_factors:
                Path(command[command.index("--clip-factors-out") + 1]).write_bytes(f"factors {out.name}".encode())
            return int(fail == f"snap {out.name}")
        if script == "teacher_kl_probe.py":
            students = probe_module.parse_students(command[command.index("--student") + 1:])
            seen["students_exist_when_probed"] = {name: Path(path).exists() for name, path in students.items()}
            (Path(command[command.index("--out") + 1]) / "probe_kl.json").write_text("{}", encoding="utf-8")
            return int(fail == "probe")
        description = json.loads(command[2])
        seen.setdefault("served", []).append((description["model"], Path(description["model"]).exists()))
        out = Path(description["out"])
        out.write_text("{}\n", encoding="utf-8")
        out.with_suffix(".summary.json").write_text("{}", encoding="utf-8")
        out.with_suffix(".server.log").write_text("log", encoding="utf-8")
        return int(fail == f"serve {Path(description['model']).name}")

    def fetch(name, source, output_mount, source_root):
        target = source_root / name
        target.mkdir(parents=True, exist_ok=True)
        return target

    summary = cal.run_plan(
        _plan(job), run=run, output_mount=mount, work_dir=work, snapped_root=snapped,
        source_root=tmp_path / "sources", scripts=SCRIPTS, fetch=fetch, free_bytes=lambda path: free,
    )  # fmt: skip
    return summary, calls, seen, mount, snapped


def _value(command, flag):
    return command[command.index(flag) + 1]


def test_a_job_collects_moments_snaps_every_variant_probes_them_all_and_serves_two(tmp_path):
    summary, calls, seen, mount, snapped = _job(tmp_path)
    assert summary["passed"] and "error" not in summary
    assert [step["step"] for step in summary["steps"]] == [
        "moments", *(f"snap {name}" for name in PROBED), "probe", *(f"serve {name}" for name in SERVED),
    ]  # fmt: skip
    assert [Path(command[1]).name for command in calls] == [
        "activation_moments.py", *["snap_by_kind.py"] * 6, "teacher_kl_probe.py", *["modal_train_eval.py"] * 2,
    ]  # fmt: skip
    stock, out = str(tmp_path / "sources" / "stock"), tmp_path / "work" / "out"
    collect = calls[0]
    assert (_value(collect, "--model"), _value(collect, "--rows"), _value(collect, "--out")) == (
        stock, "/tmp/act/calibration_rows.jsonl", str(out),
    )  # fmt: skip
    snaps = dict(zip(PROBED, calls[1:7]))
    for name, command in snaps.items():
        assert (_value(command, "--source"), _value(command, "--out")) == (stock, str(snapped / name))
        # Every variant reads the moments, so each reports its error weighted by them, whatever its calibration.
        assert _value(command, "--activation-moments") == str(out / "activation_moments.safetensors")
        assert ("--clip-factors-out" in command) == (name in SEARCHED)
    assert _value(snaps["stock_w3_act_g32"], "--clip-factors-out") == str(
        out / "stock_w3_act_g32.clip_factors.safetensors"
    )
    probed = calls[7]
    assert (_value(probed, "--teacher"), _value(probed, "--rows")) == (stock, "/tmp/act/probe_rows.jsonl")
    assert probed[probed.index("--student") + 1:] == [f"{name}={snapped / name}" for name in PROBED]
    assert seen["students_exist_when_probed"] == {name: True for name in PROBED}  # six checkpoints at once
    assert seen["served"] == [(str(snapped / name), True) for name in SERVED]
    client = json.loads(calls[8][2])
    assert client["requests"] == "/tmp/act/requests.jsonl" and client["sanity"] == [{"id": "s"}]
    assert client["concurrency"] == 8 and client["revision"] is None
    assert not snapped.exists()  # no snapped checkpoint outlives the job


def test_a_passed_job_leaves_the_calibration_with_checksums_and_the_served_files_where_the_sweep_puts_them(tmp_path):
    summary, _, _, mount, _ = _job(tmp_path)
    results = mount / "calibration" / "act_full"
    assert sorted(path.name for path in results.iterdir()) == sorted({
        *cal.report_files(_plan()), *cal.calibration_files(_plan()),
    })  # fmt: skip
    checksums = json.loads((results / "checksums.json").read_text(encoding="utf-8"))
    assert list(checksums) == cal.calibration_files(_plan()) and checksums == summary["checksums"]
    for name, entry in checksums.items():
        content = (results / name).read_bytes()
        assert entry == {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
    assert (results / "stock_w3_act_g32.clip_factors.safetensors").read_bytes() == b"factors stock_w3_act_g32"
    assert json.loads((results / "summary.json").read_text(encoding="utf-8")) == summary
    for name in SERVED:
        served = mount / "gate4_mixed_sweep" / name
        assert sorted(path.name for path in served.iterdir()) == sorted(sweep.VARIANT_FILES)
        assert json.loads((served / "snap_report.json").read_text(encoding="utf-8")) == {"variant": name}
    assert sorted(path.name for path in (mount / "gate4_mixed_sweep").iterdir()) == sorted(SERVED)

    sanity, calls, _, mount, _ = _job(tmp_path / "sanity", "act_sanity")
    assert sanity["passed"] and [step["step"] for step in sanity["steps"]] == [
        "moments", "snap stock_w4_attn_down_act", "probe",
    ]  # fmt: skip
    assert not (mount / "gate4_mixed_sweep").exists()


@pytest.mark.parametrize(("fail", "ran"), [
    ("moments", 1), ("snap stock_w3_mse_g32", 3), ("probe", 8), ("serve stock_w3_act_g32", 9),
])  # fmt: skip
def test_a_job_stops_at_the_step_that_fails_and_publishes_no_calibration(tmp_path, fail, ran):
    summary, calls, _, mount, snapped = _job(tmp_path, fail=fail)
    assert not summary["passed"] and len(calls) == ran and summary["steps"][-1]["step"] == fail
    assert summary["steps"][-1]["exit"] == 1 and "checksums" not in summary
    results = mount / "calibration" / "act_full"
    assert (results / "summary.json").exists() and (results / "moments_report.json").exists()
    assert not (results / "checksums.json").exists()
    assert not any(path.name.endswith("clip_factors.safetensors") for path in results.iterdir())
    assert (results / "stock_w3_mse_g32.snap_report.json").exists() == (fail != "moments")
    assert (results / "probe_kl.json").exists() == fail.startswith(("probe", "serve"))
    assert not snapped.exists()


def test_a_job_does_not_start_on_a_disk_too_small_for_its_checkpoints_or_without_its_source(tmp_path):
    needed = 8 * cal.CHECKPOINT_BYTES  # six snapped checkpoints, the stock model and room to work
    summary, calls, _, mount, _ = _job(tmp_path / "small", free=needed - 1)
    assert not summary["passed"] and calls == [] and f"{needed:,} are needed" in summary["error"]
    assert (mount / "calibration" / "act_full" / "summary.json").exists()
    assert _job(tmp_path / "enough", free=needed)[0]["passed"]

    def fetch(name, source, output_mount, source_root):
        raise OSError("the Hub is unreachable")

    ran = []
    summary = cal.run_plan(
        _plan(), run=lambda command: ran.append(command) or 0, output_mount=tmp_path / "outputs",
        work_dir=tmp_path / "work", snapped_root=tmp_path / "snapped", source_root=tmp_path / "sources",
        fetch=fetch, free_bytes=lambda path: 10**12,
    )  # fmt: skip
    assert not summary["passed"] and "the Hub is unreachable" in summary["error"] and ran == []


def test_calibration_files_are_read_back_from_the_bucket_before_their_checksums_are_written(tmp_path, monkeypatch):
    summary, _, _, mount, _ = _job(tmp_path / "missing", skip_factors="stock_w3_act_g32")
    assert not summary["passed"] and summary["error"] == "stock_w3_act_g32.clip_factors.safetensors was not written"
    assert not (mount / "calibration" / "act_full" / "checksums.json").exists()

    out, remote = tmp_path / "out", tmp_path / "remote"
    out.mkdir()
    (out / "a.safetensors").write_bytes(b"a" * 100)
    assert cal.publish_calibration(out, remote, ["a.safetensors"]) == {
        "a.safetensors": {"sha256": hashlib.sha256(b"a" * 100).hexdigest(), "bytes": 100},
    }
    assert cal.file_sha256(remote / "a.safetensors") == hashlib.sha256(b"a" * 100).hexdigest()
    (remote / "checksums.json").unlink()
    monkeypatch.setattr(cal.shutil, "copyfile", lambda source, target: Path(target).write_bytes(b"a" * 99))
    with pytest.raises(ValueError, match="a.safetensors reads back from the bucket with another SHA-256"):
        cal.publish_calibration(out, remote, ["a.safetensors"])
    assert not (remote / "checksums.json").exists()


def test_the_scripts_a_job_runs_are_the_ones_its_steps_call_and_head_must_hold_them(tmp_path, monkeypatch):
    _, calls, _, _, _ = _job(tmp_path)
    called = {Path(command[1]).name for command in calls}
    # teacher_kl_probe.py imports the scorer; the launcher itself is what the job starts.
    assert called | {"hf_jobs_act_calibration.py", "three_way_scorer.py"} == set(cal.JOB_SCRIPTS)
    assert all((SCRIPTS / name).is_file() for name in cal.JOB_SCRIPTS)
    listed = "scripts/edgethink/snap_by_kind.py\nscripts/edgethink/modal_train_eval.py\n"
    monkeypatch.setattr(
        cal.subprocess, "run", lambda command, **_: types.SimpleNamespace(stdout=listed, returncode=0)
    )
    assert cal.uncommitted_job_scripts() == [
        "hf_jobs_act_calibration.py", "activation_moments.py", "teacher_kl_probe.py", "three_way_scorer.py",
    ]  # fmt: skip


def test_the_commands_of_a_job_parse_with_the_scripts_own_parsers(tmp_path, monkeypatch):
    _, calls, _, _, snapped = _job(tmp_path)
    out = tmp_path / "work" / "out"
    asked: dict[str, dict] = {}

    def snap(source, out, assignment, **options):
        asked[out.name] = {"source": source, "assignment": assignment, **options}
        return {"snapped_layers": 258, "snap_error": {"all": {}}}

    monkeypatch.setattr(snap_module, "snap", snap)
    for command in calls[1:7]:
        assert snap_module.main([*command[2:], "--device", "cpu"]) == 0
    assert list(asked) == PROBED
    for name, options in asked.items():
        assert options["source"] == tmp_path / "sources" / "stock" and options["default_bits"] == 3
        assert options["activation_moments"] == out / "activation_moments.safetensors"
        expected = out / f"{name}.clip_factors.safetensors" if name in SEARCHED else None
        assert options["clip_factors_out"] == expected
    grids = {name: (o["assignment"], o["group_size"], o["calibration"], o["calibration_by_kind"])
             for name, o in asked.items()}  # fmt: skip
    wider = {"attention": 4, "down_proj": 4}
    assert grids == {
        "stock_w3_ptq_g32": ({}, 32, "rtn", {}),
        "stock_w3_mse_g32": ({}, 32, "mse", {}),
        "stock_w3_act_g32": ({}, 32, "act", {}),
        "stock_w4_attn_down": (wider, 64, "rtn", {}),
        "stock_w4_attn_down_mse": (wider, 64, "rtn", {"gate_proj": "mse", "up_proj": "mse"}),
        "stock_w4_attn_down_act": (wider, 64, "rtn", {"gate_proj": "act", "up_proj": "act"}),
    }

    collected = {}

    def collect(model, rows, out, module_manifest, device):
        collected.update(model=model, rows=rows, out=out, device=device)
        return {"by_kind": {}}

    monkeypatch.setattr(moments_module, "collect", collect)
    assert moments_module.main([*calls[0][2:], "--device", "cpu"]) == 0
    assert collected == {
        "model": str(tmp_path / "sources" / "stock"), "rows": Path("/tmp/act/calibration_rows.jsonl"), "out": out,
        "device": "cpu",
    }  # fmt: skip

    def stop(path):
        raise KeyboardInterrupt  # the arguments are read: nothing is loaded

    monkeypatch.setattr(probe_module.scorer, "read_rows", stop)
    with pytest.raises(KeyboardInterrupt):
        probe_module.main([*calls[7][2:], "--device", "cpu"])


def _files(tmp_path, suites=("mmlu_pro_non_math", "dev_math")):
    rows = tmp_path / "rows"
    rows.mkdir(parents=True, exist_ok=True)
    for name in cal.ROW_FILES:
        (rows / name).write_text('{"id": "r"}\n', encoding="utf-8")
    requests = tmp_path / "requests.jsonl"
    requests.write_text("".join(json.dumps({"id": f"{suite}::{i}"}) + "\n" for suite in suites for i in range(2)),
                        encoding="utf-8")  # fmt: skip
    sanity = tmp_path / "sanity.json"
    sanity.write_text('[{"id": "sanity/arithmetic"}]', encoding="utf-8")
    return ["--bucket", BUCKET, "--rows-dir", str(rows), "--requests", str(requests)], str(sanity)


def test_the_default_is_a_dry_run_that_sends_nothing(tmp_path, capsys):
    hf = FakeHF()
    base, sanity = _files(tmp_path)
    assert cal.main([*base, "--job", "act_full", "--sanity", sanity], run_cli=hf) == 0
    out = capsys.readouterr().out
    assert "job act_full: snaps and probes 6 variants" in out and "on 4 requests" in out
    assert "rtx-pro-6000 for at most 80m: $3.67" in out  # under the four dollars the job may cost
    assert "--dry-run" in out and "edgethink-cal-act_full" in out and hf.calls == []
    with pytest.raises(SystemExit, match="job act_full answers requests: --sanity is required"):
        cal.main([*base, "--job", "act_full"], run_cli=hf)
    assert cal.main([*base, "--job", "act_sanity"], run_cli=hf) == 0  # it serves nothing
    for bad in (["--timeout", "3h"], ["--wait"], ["--job", "sweep1"]):
        with pytest.raises(SystemExit):
            cal.main([*base, "--job", "act_full", "--sanity", sanity, *bad], run_cli=hf)
    with pytest.raises(SystemExit, match="--bucket, --job, --rows-dir and --requests are required"):
        cal.main(base, run_cli=hf)
    other, sanity = _files(tmp_path / "other", suites=("ifeval",))
    with pytest.raises(SystemExit, match="holds the suites .'ifeval'.; job act_full answers"):
        cal.main([*other, "--job", "act_full", "--sanity", sanity], run_cli=hf)
    (tmp_path / "rows" / "probe_rows.jsonl").unlink()
    with pytest.raises(SystemExit, match="probe_rows.jsonl is not a file"):
        cal.main([*base, "--job", "act_sanity"], run_cli=hf)
    assert hf.calls == []


def _submit_setup(monkeypatch, tmp_path, job="act_full"):
    monkeypatch.setattr(cal.shutil, "which", lambda name: "/usr/bin/hf")
    monkeypatch.setattr(cal.jobs, "tracked_changes", lambda: [])
    monkeypatch.setattr(cal, "uncommitted_job_scripts", lambda: [])
    monkeypatch.setattr(cal.jobs, "build_checkout_archive", lambda destination: (
        destination.parent.mkdir(parents=True, exist_ok=True), destination.write_bytes(b"archive"),
        {"files": 3, "bytes": 7, "sha256": "ab" * 32},
    )[2])  # fmt: skip
    monkeypatch.setattr(cal.time, "sleep", lambda seconds: None)
    base, sanity = _files(tmp_path)
    return [
        *base, "--job", job, "--sanity", sanity, "--stage-dir", str(tmp_path / "stage"),
        "--log-dir", str(tmp_path / "logs"), "--out-dir", str(tmp_path / "out"),
        "--sweep-dir", str(tmp_path / "sweep"),
    ]  # fmt: skip


def test_submit_and_wait_uploads_to_the_private_bucket_and_collects_the_reports(monkeypatch, tmp_path, capsys):
    base = _submit_setup(monkeypatch, tmp_path)
    steps = [{"step": "moments", "exit": 0, "seconds": 100.0}]
    hf = FakeHF(summary={"job": "act_full", "passed": True, "steps": steps})
    assert cal.main([*base, "--submit", "--wait"], run_cli=hf) == 0
    verbs = hf.verbs()
    assert verbs[0] == "buckets info" and verbs.index("buckets cp") < verbs.index("jobs run")
    uploads = [command[4] for command in hf.calls[: verbs.index("jobs run")] if command[1:3] == ["buckets", "cp"]]
    remote = f"hf://buckets/{BUCKET}/calibration/act_full"
    assert uploads == [f"{remote}/_inputs/{name}" for name in (
        "edgethink_checkout.tar.gz", "calibration_rows.jsonl", "probe_rows.jsonl", "requests.jsonl", "plan.json",
    )]  # fmt: skip
    plan = json.loads((tmp_path / "stage" / "cal_act_full_plan.json").read_text(encoding="utf-8"))
    assert plan == cal.build_plan(CONFIG, "act_full", sanity=[{"id": "sanity/arithmetic"}], concurrency=96)
    assert not any("--namespace" in command for command in hf.calls) and "jobs cancel" not in verbs
    fetched = [command[3] for command in hf.calls[verbs.index("jobs run"):] if command[1:3] == ["buckets", "cp"]]
    served = [f"hf://buckets/{BUCKET}/gate4_mixed_sweep/{name}/{file}" for name in SERVED
              for file in sweep.VARIANT_FILES]  # fmt: skip
    assert fetched == [*(f"{remote}/{file}" for file in cal.report_files(plan)), *served]
    assert not any("clip_factors" in path for path in fetched)  # the factors stay in the bucket
    for file in cal.report_files(plan):
        assert (tmp_path / "out" / file).exists()
    for name in SERVED:
        assert (tmp_path / "sweep" / name / "completions.jsonl").exists()
    defaults = cal.build_parser().parse_args([])
    assert defaults.sweep_dir is None and defaults.out_dir is None  # the repository's artifacts, unless told
    report = json.loads((tmp_path / "logs" / "hf_cal_act_full.json").read_text(encoding="utf-8"))
    assert report["passed"] and report["stage"] == "COMPLETED" and report["still_active"] == []
    assert report["cost"] == {"flavor": "rtx-pro-6000", "running_seconds": 3600, "dollars_per_hour": 2.75,
                              "dollars": 2.75}  # fmt: skip
    assert report["summary"]["steps"] == steps and report["requests"] == 4
    assert (tmp_path / "logs" / "hf_cal_act_full.log").read_text(encoding="utf-8") == "the job's log\n"
    assert "HF_TOKEN=" not in capsys.readouterr().out


def test_a_job_whose_summary_failed_is_not_reported_as_passed(monkeypatch, tmp_path):
    base = _submit_setup(monkeypatch, tmp_path, job="act_sanity")
    hf = FakeHF(summary={"job": "act_sanity", "passed": False, "steps": [{"step": "moments", "exit": 1}]})
    assert cal.main([*base, "--submit", "--wait"], run_cli=hf) == 1
    report = json.loads((tmp_path / "logs" / "hf_cal_act_sanity.json").read_text(encoding="utf-8"))
    assert not report["passed"] and report["stage"] == "COMPLETED"


def test_nothing_is_uploaded_to_a_bucket_that_is_not_private_or_from_a_tree_head_does_not_hold(monkeypatch, tmp_path):
    base = _submit_setup(monkeypatch, tmp_path)
    public = FakeHF(private=False)
    assert cal.main([*base, "--submit", "--wait"], run_cli=public) == 2
    assert public.verbs() == ["buckets info"]

    monkeypatch.setattr(cal.jobs, "tracked_changes", lambda: ["quantization/mixed_precision.py"])
    with pytest.raises(SystemExit, match="1 tracked file.s. differ from HEAD"):
        cal.main([*base, "--submit"], run_cli=FakeHF())
    monkeypatch.setattr(cal.jobs, "tracked_changes", lambda: [])
    monkeypatch.setattr(cal, "uncommitted_job_scripts", lambda: ["activation_moments.py"])
    with pytest.raises(SystemExit, match="HEAD does not hold .'activation_moments.py'."):
        cal.main([*base, "--submit"], run_cli=FakeHF())
    monkeypatch.setattr(cal, "uncommitted_job_scripts", lambda: [])

    ticks = iter(range(0, 10**9, 5000))
    monkeypatch.setattr(cal.time, "monotonic", lambda: next(ticks))
    hanging = FakeHF(stages=("RUNNING",))
    assert cal.main([*base, "--submit", "--wait"], run_cli=hanging) == 1
    assert "jobs cancel" in hanging.verbs()  # no summary, and the job did not end by itself
    report = json.loads((tmp_path / "logs" / "hf_cal_act_full.json").read_text(encoding="utf-8"))
    assert not report["passed"] and report["cancelled"] is True and report["summary"] is None
