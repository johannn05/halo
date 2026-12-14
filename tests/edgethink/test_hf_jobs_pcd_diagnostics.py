"""CPU tests of the precision-diagnostic jobs on Hugging Face Jobs.

No job is submitted, no model is loaded and nothing is snapped: the ``hf`` CLI and the commands a job runs are
stand-ins that record what they were asked.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import hf_jobs_pcd_diagnostics as pcd  # noqa: E402
import launcher_common as common  # noqa: E402
import snap_by_kind as snap_module  # noqa: E402
import three_way_scorer as scorer  # noqa: E402

BUCKET = "someone/edgethink-runs"
JOB_ID = "e" * 24
STOCK_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"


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
            text = json.dumps(self.summary) if command[3].endswith("summary.json") else "a line\n"
            Path(command[4]).write_text(text, encoding="utf-8")
        elif verb == "jobs run":
            out = json.dumps({"id": JOB_ID})
        elif verb == "jobs inspect":
            stage = self.stages.pop(0) if len(self.stages) > 1 else self.stages[0]
            record = {"id": JOB_ID, "status": {"stage": stage}, "flavor": "rtx-pro-6000",
                      "durations": {"running_secs": 600}}  # fmt: skip
            out = json.dumps(record)
        elif verb == "jobs logs":
            out = "the job's log\n"
        elif verb == "jobs ls":
            out = "[]"
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")

    def verbs(self):
        return [" ".join(command[1:3]) for command in self.calls]


def test_a_plan_is_the_active_grid_on_run_c_and_reads_the_teacher_only_to_score():
    plans = {job: pcd.build_plan(job, sanity=[{"id": "s"}], concurrency=8) for job in pcd.JOBS}
    assert sorted(plans) == ["baseline", "branches", "three_way"]
    for job, plan in plans.items():
        assert plan["remote_dir"] == f"pcd_diagnostics/{job}" and plan["input"] == "/tmp/pcd/input.jsonl"
        assert (plan["bits"], plan["group_size"]) == (common.QUANTIZER["bits"], common.QUANTIZER["group_size"])
        assert (plan["bits"], plan["group_size"]) == (3, 64)
        assert plan["sources"]["runC_master"] == {"bucket_path": "checkpoints/runC_master_bf16"}
        assert plan["sanity"] == [{"id": "s"}] and plan["concurrency"] == 8
    assert plans["three_way"]["sources"]["stock"] == {"model": "google/gemma-4-E4B-it", "revision": STOCK_REVISION}
    assert plans["baseline"]["sources"] == plans["three_way"]["sources"]
    assert list(plans["branches"]["sources"]) == ["runC_master"]  # nothing is scored: the teacher is not fetched
    assert [(plans[job]["generate"], plans[job]["score"]) for job in ("three_way", "baseline", "branches")] == [
        (False, True), (True, True), (True, False),
    ]  # fmt: skip
    assert pcd.result_files(plans["three_way"]) == ("snap_report.json", "positions.pt", "scorer_report.json")
    assert pcd.result_files(plans["branches"]) == (
        "snap_report.json", "completions.jsonl", "completions.summary.json", "completions.server.log",
    )  # fmt: skip
    assert len(pcd.result_files(plans["baseline"])) == 6
    with pytest.raises(ValueError, match="'sweep1' is not a diagnostic job"):
        pcd.build_plan("sweep1", sanity=[], concurrency=8)


def test_the_job_command_mounts_only_the_bucket_and_never_names_a_namespace():
    command = pcd.job_command(bucket=BUCKET, job="baseline", flavor="rtx-pro-6000", timeout="1h")
    assert command[:4] == ["hf", "jobs", "run", "--dry-run"] and "--namespace" not in command
    assert command[command.index("--name") + 1] == "edgethink-pcd-baseline"
    assert command[command.index("--flavor") + 1] == "rtx-pro-6000"
    assert [command[i + 1] for i, part in enumerate(command) if part == "-v"] == [f"hf://buckets/{BUCKET}:/outputs"]
    assert command[command.index("--secrets") + 1] == "HF_TOKEN"  # a name, never a value
    assert pcd.jobs.VLLM_IMAGE in command
    shell = command[-1]
    inputs = "/outputs/pcd_diagnostics/baseline/_inputs"
    assert f"tar -xzf {inputs}/edgethink_checkout.tar.gz -C /tmp/edgethink" in shell
    assert f"cp {inputs}/input.jsonl {inputs}/plan.json /tmp/pcd/" in shell
    runner = "/tmp/edgethink/scripts/edgethink/hf_jobs_pcd_diagnostics.py"
    assert shell.endswith(f"python3 {runner} --in-job /tmp/pcd/plan.json")
    assert "reference" not in shell
    assert pcd.job_command(bucket=BUCKET, job="baseline", flavor="rtx-pro-6000", timeout="90m", submit=True)[3] == (
        "--detach"
    )
    with pytest.raises(ValueError, match="two-hour limit"):
        pcd.job_command(bucket=BUCKET, job="baseline", flavor="rtx-pro-6000", timeout="3h")


def _job(tmp_path, job, *, fail=None):
    """Run a job's plan with stand-ins that leave the files each step writes. ``fail`` names a step."""
    calls: list[list[str]] = []
    snapped, work, mount = tmp_path / "snapped", tmp_path / "work", tmp_path / "outputs"
    seen = {}

    def run(command):
        command = list(command)
        calls.append(command)
        script = Path(command[1]).name
        if script == "snap_by_kind.py":
            out = Path(command[command.index("--out") + 1])
            out.mkdir(parents=True)
            (out / "snap_report.json").write_text("{}", encoding="utf-8")
            return int(fail == "snap")
        if script == "modal_train_eval.py":
            description = json.loads(command[2])
            seen["model_exists_when_served"] = Path(description["model"]).exists()
            out = Path(description["out"])
            out.write_text("{}\n", encoding="utf-8")
            out.with_suffix(".summary.json").write_text("{}", encoding="utf-8")
            out.with_suffix(".server.log").write_text("log", encoding="utf-8")
            return int(fail == "generate")
        out = Path(command[command.index("--out") + 1])
        seen["student_exists_when_scored"] = Path(command[command.index("--student") + 1]).exists()
        (out / "positions.pt").write_bytes(b"positions")
        (out / "scorer_report.json").write_text("{}", encoding="utf-8")
        return int(fail == "score")

    def fetch(name, source, output_mount, source_root):
        target = source_root / name
        target.mkdir(parents=True, exist_ok=True)
        return target

    plan = pcd.build_plan(job, sanity=[{"id": "s"}], concurrency=8)
    summary = pcd.run_plan(
        plan, run=run, output_mount=mount, work_dir=work, snapped_dir=snapped, source_root=tmp_path / "sources",
        scripts=SCRIPTS, fetch=fetch,
    )  # fmt: skip
    return summary, calls, seen, mount, snapped


def _value(command, flag):
    return command[command.index(flag) + 1]


def test_the_three_way_job_snaps_to_the_active_grid_and_scores_its_rows(tmp_path):
    summary, calls, seen, mount, snapped = _job(tmp_path, "three_way")
    assert summary["passed"] and [step["step"] for step in summary["steps"]] == ["snap", "score"]
    snap, score = calls
    master, teacher = str(tmp_path / "sources" / "runC_master"), str(tmp_path / "sources" / "stock")
    assert Path(snap[1]).name == "snap_by_kind.py" and _value(snap, "--source") == master
    assert (_value(snap, "--default-bits"), _value(snap, "--group-size"), _value(snap, "--calibration")) == (
        "3", "64", "rtn",
    )  # fmt: skip
    assert "--bits" not in snap and "--calibration-by-kind" not in snap  # every decoder linear, absmax scales
    assert Path(score[1]).name == "three_way_scorer.py"
    assert (_value(score, "--teacher"), _value(score, "--master"), _value(score, "--student")) == (
        teacher, master, str(snapped),
    )  # fmt: skip
    assert _value(score, "--rows") == "/tmp/pcd/input.jsonl" and "--requests" not in score
    assert seen == {"student_exists_when_scored": True} and not snapped.exists()
    results = mount / "pcd_diagnostics" / "three_way"
    assert sorted(path.name for path in results.iterdir()) == [
        "positions.pt", "scorer_report.json", "snap_report.json", "summary.json",
    ]  # fmt: skip
    assert json.loads((results / "summary.json").read_text(encoding="utf-8")) == summary


def test_the_baseline_job_scores_the_tokens_its_own_student_sampled(tmp_path):
    summary, calls, seen, mount, snapped = _job(tmp_path, "baseline")
    assert summary["passed"] and [step["step"] for step in summary["steps"]] == ["snap", "generate", "score"]
    client = json.loads(calls[1][2])
    assert client["model"] == str(snapped) and client["requests"] == "/tmp/pcd/input.jsonl"
    assert client["sanity"] == [{"id": "s"}] and client["concurrency"] == 8 and client["revision"] is None
    score = calls[2]
    assert _value(score, "--requests") == "/tmp/pcd/input.jsonl" and "--rows" not in score
    assert _value(score, "--completions") == client["out"] == str(tmp_path / "work" / "out" / "completions.jsonl")
    assert _value(score, "--student") == client["model"]  # the checkpoint that was served is the one scored
    assert seen == {"model_exists_when_served": True, "student_exists_when_scored": True}
    assert len(list((mount / "pcd_diagnostics" / "baseline").iterdir())) == 7 and not snapped.exists()


def test_the_branches_job_fetches_no_teacher_and_scores_nothing(tmp_path):
    summary, calls, seen, mount, snapped = _job(tmp_path, "branches")
    assert summary["passed"] and [Path(command[1]).name for command in calls] == [
        "snap_by_kind.py", "modal_train_eval.py",
    ]  # fmt: skip
    assert not (tmp_path / "sources" / "stock").exists() and not snapped.exists()
    assert sorted(path.name for path in (mount / "pcd_diagnostics" / "branches").iterdir()) == [
        "completions.jsonl", "completions.server.log", "completions.summary.json", "snap_report.json",
        "summary.json",
    ]  # fmt: skip


@pytest.mark.parametrize(("fail", "ran"), [("snap", 1), ("generate", 2), ("score", 3)])
def test_a_job_stops_at_the_step_that_fails_and_still_saves_what_it_has(tmp_path, fail, ran):
    summary, calls, seen, mount, snapped = _job(tmp_path, "baseline", fail=fail)
    assert not summary["passed"] and len(calls) == ran and summary["steps"][-1] == {
        "step": fail, "exit": 1, "seconds": summary["steps"][-1]["seconds"],
    }  # fmt: skip
    results = mount / "pcd_diagnostics" / "baseline"
    assert (results / "snap_report.json").exists() and (results / "summary.json").exists()
    assert (results / "completions.jsonl").exists() == (fail != "snap")
    assert not snapped.exists()


def test_a_source_that_cannot_be_fetched_ends_the_job_with_a_summary(tmp_path):
    def fetch(name, source, output_mount, source_root):
        raise OSError("the bucket is not mounted")

    ran = []
    summary = pcd.run_plan(
        pcd.build_plan("three_way", sanity=[], concurrency=8), run=lambda command: ran.append(command) or 0,
        output_mount=tmp_path / "outputs", work_dir=tmp_path / "work", snapped_dir=tmp_path / "snapped",
        source_root=tmp_path / "sources", fetch=fetch,
    )  # fmt: skip
    assert not summary["passed"] and "the bucket is not mounted" in summary["error"] and ran == []
    assert (tmp_path / "outputs" / "pcd_diagnostics" / "three_way" / "summary.json").exists()


def test_the_scripts_a_job_runs_are_the_ones_its_steps_call_and_head_must_hold_them(tmp_path, monkeypatch):
    _, calls, _, _, _ = _job(tmp_path, "baseline")
    assert {Path(command[1]).name for command in calls} | {"hf_jobs_pcd_diagnostics.py"} == set(pcd.JOB_SCRIPTS)
    assert all((SCRIPTS / name).is_file() for name in pcd.JOB_SCRIPTS)
    listed = "scripts/edgethink/snap_by_kind.py\nscripts/edgethink/modal_train_eval.py\n"
    monkeypatch.setattr(
        pcd.subprocess, "run", lambda command, **_: types.SimpleNamespace(stdout=listed, returncode=0)
    )
    assert pcd.uncommitted_job_scripts() == ["hf_jobs_pcd_diagnostics.py", "three_way_scorer.py"]


def test_the_commands_of_a_job_parse_with_the_scripts_own_parsers(tmp_path, monkeypatch):
    _, calls, _, _, snapped = _job(tmp_path, "baseline")
    snap_command, _, score_command = calls
    asked = {}

    def snap(source, out, assignment, **options):
        asked.update(source=source, out=out, assignment=assignment, **options)
        return {"snapped_layers": 258, "snap_error": {"all": {}}}

    monkeypatch.setattr(snap_module, "snap", snap)
    assert snap_module.main([*snap_command[2:], "--device", "cpu"]) == 0
    assert asked["assignment"] == {} and asked["calibration_by_kind"] == {}  # every kind on the active grid
    assert (asked["default_bits"], asked["group_size"], asked["calibration"]) == (3, 64, "rtn")
    assert asked["out"] == snapped and asked["source"] == tmp_path / "sources" / "runC_master"

    parsed = {}

    def stop(*arguments, **options):
        parsed.update(master=arguments[0], student=arguments[1], teacher=options["teacher"])
        raise KeyboardInterrupt  # the arguments are read: nothing is loaded

    for name in ("input.jsonl", "completions.jsonl"):
        (tmp_path / name).write_text("", encoding="utf-8")
    command = [str(tmp_path / "input.jsonl") if part == "/tmp/pcd/input.jsonl" else part for part in score_command[2:]]
    command[command.index("--completions") + 1] = str(tmp_path / "completions.jsonl")
    monkeypatch.setattr(scorer, "completion_rows", lambda requests, completions, set_name: [
        {"id": "r", "input_ids": [1, 2, 3], "spans": [[1, 3]]},
    ])  # fmt: skip
    monkeypatch.setattr(scorer, "verify_snapped_files", stop)
    with pytest.raises(KeyboardInterrupt):
        scorer.main([*command, "--device", "cpu"])
    assert parsed == {
        "master": tmp_path / "sources" / "runC_master", "student": snapped, "teacher": tmp_path / "sources" / "stock",
    }  # fmt: skip


def _files(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text('{"id": "a"}\n{"id": "b"}\n\n', encoding="utf-8")
    sanity = tmp_path / "sanity.json"
    sanity.write_text('[{"id": "sanity/arithmetic"}]', encoding="utf-8")
    return str(source), str(sanity)


def test_the_default_is_a_dry_run_that_sends_nothing(monkeypatch, tmp_path, capsys):
    hf = FakeHF()
    source, sanity = _files(tmp_path)
    assert pcd.main(["--bucket", BUCKET, "--job", "three_way", "--input", source], run_cli=hf) == 0
    out = capsys.readouterr().out
    assert "job three_way: 2 rows of" in out and "rtx-pro-6000 for at most 1h: $2.75" in out
    assert "--dry-run" in out and "edgethink-pcd-three_way" in out and hf.calls == []
    with pytest.raises(SystemExit, match="job baseline answers requests: --sanity is required"):
        pcd.main(["--bucket", BUCKET, "--job", "baseline", "--input", source], run_cli=hf)
    assert pcd.main(["--bucket", BUCKET, "--job", "baseline", "--input", source, "--sanity", sanity], run_cli=hf) == 0
    for bad in (["--timeout", "3h"], ["--wait"]):
        with pytest.raises(SystemExit):
            pcd.main(["--bucket", BUCKET, "--job", "three_way", "--input", source, *bad], run_cli=hf)
    with pytest.raises(SystemExit):
        pcd.main(["--bucket", BUCKET, "--job", "three_way"], run_cli=hf)

    def refuse(path):
        raise ValueError(f"{path} is under reference/, which is never uploaded")

    monkeypatch.setattr(pcd.vllm_jobs, "require_uploadable", refuse)
    with pytest.raises(SystemExit, match="never uploaded"):
        pcd.main(["--bucket", BUCKET, "--job", "three_way", "--input", source], run_cli=hf)
    assert hf.calls == []


def _submit_setup(monkeypatch, tmp_path, job="baseline"):
    monkeypatch.setattr(pcd.shutil, "which", lambda name: "/usr/bin/hf")
    monkeypatch.setattr(pcd.jobs, "tracked_changes", lambda: [])
    monkeypatch.setattr(pcd, "uncommitted_job_scripts", lambda: [])
    monkeypatch.setattr(pcd.jobs, "build_checkout_archive", lambda destination: (
        destination.parent.mkdir(parents=True, exist_ok=True), destination.write_bytes(b"archive"),
        {"files": 3, "bytes": 7, "sha256": "ab" * 32},
    )[2])  # fmt: skip
    monkeypatch.setattr(pcd.time, "sleep", lambda seconds: None)
    source, sanity = _files(tmp_path)
    return [
        "--bucket", BUCKET, "--job", job, "--input", source, "--sanity", sanity,
        "--stage-dir", str(tmp_path / "stage"), "--log-dir", str(tmp_path / "logs"),
        "--out-dir", str(tmp_path / "out"),
    ]  # fmt: skip


def test_submit_and_wait_uploads_to_the_private_bucket_and_collects_the_jobs_files(monkeypatch, tmp_path, capsys):
    base = _submit_setup(monkeypatch, tmp_path)
    steps = [{"step": name, "exit": 0, "seconds": 100.0} for name in ("snap", "generate", "score")]
    hf = FakeHF(summary={"job": "baseline", "passed": True, "steps": steps})
    assert pcd.main([*base, "--submit", "--wait"], run_cli=hf) == 0
    verbs = hf.verbs()
    assert verbs[0] == "buckets info" and verbs.index("buckets cp") < verbs.index("jobs run")
    uploads = [command[4] for command in hf.calls[: verbs.index("jobs run")] if command[1:3] == ["buckets", "cp"]]
    remote = f"hf://buckets/{BUCKET}/pcd_diagnostics/baseline"
    assert uploads == [f"{remote}/_inputs/edgethink_checkout.tar.gz", f"{remote}/_inputs/input.jsonl",
                       f"{remote}/_inputs/plan.json"]  # fmt: skip
    plan = json.loads((tmp_path / "stage" / "pcd_baseline_plan.json").read_text(encoding="utf-8"))
    assert plan == pcd.build_plan("baseline", sanity=[{"id": "sanity/arithmetic"}], concurrency=96)
    assert not any("--namespace" in command for command in hf.calls) and "jobs cancel" not in verbs
    fetched = [command[3] for command in hf.calls[verbs.index("jobs run"):] if command[1:3] == ["buckets", "cp"]]
    assert fetched == [f"{remote}/{file}" for file in (*pcd.result_files(plan), "summary.json")]
    for file in (*pcd.result_files(plan), "summary.json"):
        assert (tmp_path / "out" / file).exists()
    report = json.loads((tmp_path / "logs" / "hf_pcd_baseline.json").read_text(encoding="utf-8"))
    assert report["passed"] and report["stage"] == "COMPLETED" and report["still_active"] == []
    assert report["cost"] == {"flavor": "rtx-pro-6000", "running_seconds": 600, "dollars_per_hour": 2.75,
                              "dollars": 0.4583}  # fmt: skip
    assert report["summary"]["steps"] == steps and report["rows"] == 2
    assert (tmp_path / "logs" / "hf_pcd_baseline.log").read_text(encoding="utf-8") == "the job's log\n"
    assert "HF_TOKEN=" not in capsys.readouterr().out


def test_a_job_whose_summary_failed_is_not_reported_as_passed(monkeypatch, tmp_path):
    base = _submit_setup(monkeypatch, tmp_path, job="branches")
    hf = FakeHF(summary={"job": "branches", "passed": False, "steps": [{"step": "snap", "exit": 1, "seconds": 9.0}]})
    assert pcd.main([*base, "--submit", "--wait"], run_cli=hf) == 1
    report = json.loads((tmp_path / "logs" / "hf_pcd_branches.json").read_text(encoding="utf-8"))
    assert not report["passed"] and report["stage"] == "COMPLETED"


def test_nothing_is_uploaded_to_a_bucket_that_is_not_private_and_a_job_that_hangs_is_cancelled(monkeypatch, tmp_path):
    base = _submit_setup(monkeypatch, tmp_path)
    public = FakeHF(private=False)
    assert pcd.main([*base, "--submit", "--wait"], run_cli=public) == 2
    assert public.verbs() == ["buckets info"]

    monkeypatch.setattr(pcd.jobs, "tracked_changes", lambda: ["scripts/edgethink/three_way_scorer.py"])
    with pytest.raises(SystemExit, match="1 tracked file.s. differ from HEAD"):
        pcd.main([*base, "--submit"], run_cli=FakeHF())
    monkeypatch.setattr(pcd.jobs, "tracked_changes", lambda: [])
    monkeypatch.setattr(pcd, "uncommitted_job_scripts", lambda: ["three_way_scorer.py"])
    with pytest.raises(SystemExit, match="HEAD does not hold .'three_way_scorer.py'."):
        pcd.main([*base, "--submit"], run_cli=FakeHF())
    monkeypatch.setattr(pcd, "uncommitted_job_scripts", lambda: [])

    ticks = iter(range(0, 10**9, 4000))
    monkeypatch.setattr(pcd.time, "monotonic", lambda: next(ticks))
    hanging = FakeHF(stages=("RUNNING",))
    assert pcd.main([*base, "--submit", "--wait"], run_cli=hanging) == 1
    assert "jobs cancel" in hanging.verbs()  # no summary, and the job did not end by itself
    report = json.loads((tmp_path / "logs" / "hf_pcd_baseline.json").read_text(encoding="utf-8"))
    assert not report["passed"] and report["cancelled"] is True and report["summary"] is None
