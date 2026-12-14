"""CPU tests of the snapped-checkpoint sweep on Hugging Face Jobs.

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

import hf_jobs_snap_sweep as sweep  # noqa: E402
import launcher_common as common  # noqa: E402
from quantization.mixed_precision import resolve_bits_by_kind, resolve_calibration_by_kind  # noqa: E402

BUCKET = "someone/edgethink-runs"
JOB_ID = "d" * 24
CONFIG = sweep.load_config()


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
                      "durations": {"running_secs": 1200}}
            out = json.dumps(record)
        elif verb == "jobs logs":
            out = "the job's log\n"
        elif verb == "jobs ls":
            out = "[]"
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")

    def verbs(self):
        return [" ".join(command[1:3]) for command in self.calls]


def test_the_sweeps_are_six_variants_of_run_c_and_nine_of_the_stock_model_each_in_one_job():
    assert CONFIG["default_bits"] == common.QUANTIZER["bits"] == 3
    assert CONFIG["group_size"] == common.QUANTIZER["group_size"] == 64
    assert CONFIG["suites"] == ["mmlu_pro_non_math", "dev_math"]
    names = [name for job in CONFIG["jobs"].values() for name in job]
    calibrated = sorted(set(CONFIG["variants"]) - set(names))                   # a calibration job snaps these
    assert calibrated == ["stock_w3_act_g32", "stock_w4_attn_down_act"]
    assert len(names) == len(set(names)) == 15                                  # each other variant in one job
    probed = {name for job in CONFIG["calibration_jobs"].values() for name in job["probe"]}
    assert set(calibrated) <= probed <= set(CONFIG["variants"])
    assert list(CONFIG["jobs"]) == [
        "sweep1", "sweep2", "stock_cliff_a", "stock_cliff_b", "stock_w4_ret", "stock_attn_down_mse",
    ]  # fmt: skip
    assert CONFIG["variants"]["runC_master_bf16"]["bits"] is None               # the master weights as they are
    for name, variant in CONFIG["variants"].items():
        assert variant["source"] == ("stock" if name.startswith("stock") else "runC_master"), name
        if variant["bits"] is not None:
            widths = resolve_bits_by_kind(variant["bits"], CONFIG["default_bits"])
            assert set(widths.values()) <= {3, 4}, name
            assert (4 in widths.values()) == ("_w4_" in name), name
    everything = {kind: 4 for kind in resolve_bits_by_kind({}, 3)}
    for name in ("runC_w4_all", "stock_w4_ptq_g64", "stock_w4_ptq_g64_ifeval_bfcl"):
        assert resolve_bits_by_kind(CONFIG["variants"][name]["bits"], 3) == everything
    assert CONFIG["sources"]["stock"] == {"model": common.MODEL_ID, "revision": sweep.jobs.MODEL_REVISION}


def test_the_stock_jobs_carry_each_variant_s_group_size_calibration_and_suites():
    grids = {
        job: [(v["name"], v["bits"], v["group_size"], v["calibration"]) for v in
              sweep.build_plan(CONFIG, job, sanity=[], concurrency=96)["variants"]]
        for job in ("stock_cliff_a", "stock_cliff_b", "stock_w4_ret")
    }
    assert grids["stock_cliff_a"] == [
        ("stock_w3_mse_g64", {}, 64, "mse"), ("stock_w3_ptq_g32", {}, 32, "rtn"), ("stock_w3_mse_g32", {}, 32, "mse"),
    ]  # fmt: skip
    assert grids["stock_cliff_b"] == [
        ("stock_w4_o_down", {"o_proj": 4, "down_proj": 4}, 64, "rtn"),
        ("stock_w4_attn_down", {"attention": 4, "down_proj": 4}, 64, "rtn"),
        ("stock_w4_mlp", {"mlp": 4}, 64, "rtn"),
    ]
    assert grids["stock_w4_ret"] == [("stock_w4_ptq_g64_ifeval_bfcl", {"attention": 4, "mlp": 4}, 64, "rtn")]
    for job in ("stock_cliff_a", "stock_cliff_b", "sweep1"):
        assert sweep.build_plan(CONFIG, job, sanity=[], concurrency=96)["suites"] == ["mmlu_pro_non_math", "dev_math"]
    retention = sweep.build_plan(CONFIG, "stock_w4_ret", sanity=[], concurrency=96)
    assert retention["suites"] == ["ifeval", "bfcl_tool_use"] and list(retention["sources"]) == ["stock"]
    # The bits of the retention variant are those of the variant whose other two suites are already scored.
    assert CONFIG["variants"]["stock_w4_ptq_g64_ifeval_bfcl"]["bits"] == CONFIG["variants"]["stock_w4_ptq_g64"]["bits"]

    mixed = json.loads(json.dumps(CONFIG))
    mixed["jobs"]["stock_cliff_a"].append("stock_w4_ptq_g64_ifeval_bfcl")
    with pytest.raises(ValueError, match="answer different suites"):
        sweep.build_plan(mixed, "stock_cliff_a", sanity=[], concurrency=96)
    for key, value, message in (
        ("group_size", 16, "group_size must be one of"), ("calibration", "gptq", "calibration must be one of"),
        ("bits", {"lm_head": 4}, "not a module kind"),
        ("calibration_by_kind", {"lm_head": "mse"}, "'lm_head' is not a module kind"),
        ("calibration_by_kind", {"gate_proj": "gptq"}, "calibration must be one of .* got 'gptq'"),
        ("calibration_by_kind", {"mlp": "mse", "up_proj": "rtn"}, "up_proj is given mse and rtn"),
    ):
        broken = json.loads(json.dumps(CONFIG))
        broken["variants"]["stock_w3_mse_g64"][key] = value
        with pytest.raises(ValueError, match=message):
            sweep.build_plan(broken, "stock_cliff_a", sanity=[], concurrency=96)


def test_a_plan_holds_the_job_s_variants_in_order_and_only_the_sources_they_read():
    sanity = [{"id": "sanity/one", "prompt": "p", "max_tokens": 4}]
    plan = sweep.build_plan(CONFIG, "sweep1", sanity=sanity, concurrency=32)
    assert [variant["name"] for variant in plan["variants"]] == CONFIG["jobs"]["sweep1"]
    assert CONFIG["jobs"]["sweep1"] == ["runC_master_bf16", "runC_w4_attn", "runC_w4_o_down"]
    assert plan["variants"][0]["bits"] is None and plan["variants"][2]["bits"] == {"o_proj": 4, "down_proj": 4}
    assert list(plan["sources"]) == ["runC_master"] and plan["remote_dir"] == "gate4_mixed_sweep"
    assert plan["requests"] == "/tmp/sweep/requests.jsonl" and plan["sanity"] == sanity and plan["concurrency"] == 32
    assert plan["default_bits"] == 3 and plan["suites"] == ["mmlu_pro_non_math", "dev_math"]
    assert all((v["group_size"], v["calibration"]) == (64, "rtn") for v in plan["variants"])
    assert all(v["calibration_by_kind"] == {} for v in plan["variants"])
    assert sorted(sweep.build_plan(CONFIG, "sweep2", sanity=[], concurrency=96)["sources"]) == ["runC_master", "stock"]

    with pytest.raises(ValueError, match="'sweep9' is not a job of the sweep"):
        sweep.build_plan(CONFIG, "sweep9", sanity=[], concurrency=96)
    broken = json.loads(json.dumps(CONFIG))
    broken["jobs"]["sweep1"].append("runC_w5")
    with pytest.raises(ValueError, match="names the variant 'runC_w5'"):
        sweep.build_plan(broken, "sweep1", sanity=[], concurrency=96)
    broken = json.loads(json.dumps(CONFIG))
    broken["variants"]["runC_w4_attn"]["source"] = "elsewhere"
    with pytest.raises(ValueError, match="reads the source 'elsewhere'"):
        sweep.build_plan(broken, "sweep1", sanity=[], concurrency=96)


def test_the_job_command_mounts_only_the_bucket_and_never_names_a_namespace():
    command = sweep.sweep_job_command(CONFIG, bucket=BUCKET, job="sweep1", flavor="rtx-pro-6000", timeout="2h")
    assert command[:4] == ["hf", "jobs", "run", "--dry-run"] and "--namespace" not in command
    assert command[command.index("--name") + 1] == "edgethink-sweep-sweep1"
    assert command[command.index("--flavor") + 1] == "rtx-pro-6000"
    assert [command[i + 1] for i, part in enumerate(command) if part == "-v"] == [f"hf://buckets/{BUCKET}:/outputs"]
    assert command[command.index("--secrets") + 1] == "HF_TOKEN"            # a name, never a value
    assert sweep.jobs.VLLM_IMAGE in command
    shell = command[-1]
    assert "tar -xzf /outputs/gate4_mixed_sweep/_jobs/sweep1/edgethink_checkout.tar.gz -C /tmp/edgethink" in shell
    runner = "/tmp/edgethink/scripts/edgethink/hf_jobs_snap_sweep.py"
    assert shell.endswith(f"python3 {runner} --in-job /tmp/sweep/plan.json")
    assert "reference" not in shell
    submitted = sweep.sweep_job_command(
        CONFIG, bucket=BUCKET, job="sweep1", flavor="rtx-pro-6000", timeout="90m", submit=True
    )
    assert submitted[3] == "--detach"
    with pytest.raises(ValueError, match="two-hour limit"):
        sweep.sweep_job_command(CONFIG, bucket=BUCKET, job="sweep1", flavor="rtx-pro-6000", timeout="3h")


def _job(tmp_path, plan, *, fail=None):
    """Run a plan with stand-ins: the source is an empty directory, the snap writes a report and the client a
    completions file. ``fail`` is ``(variant, "snap" or "client")``."""
    calls: list[list[str]] = []
    state = {"variant": None, "snapped_seen_by_client": []}
    snapped, work, mount = tmp_path / "snapped", tmp_path / "work", tmp_path / "outputs"

    def run(command):
        command = list(command)
        calls.append(command)
        script = Path(command[1]).name
        if script == "snap_by_kind.py":
            out = Path(command[command.index("--out") + 1])
            assert not out.exists()                                 # the directory of the variant before is gone
            out.mkdir(parents=True)
            (out / "snap_report.json").write_text(json.dumps({"bits": command[command.index("--bits") + 1:]}))
            state["variant"] = sum(Path(c[1]).name == "modal_train_eval.py" for c in calls)
            return 1 if fail == (plan["variants"][state["variant"]]["name"], "snap") else 0
        description = json.loads(command[2])
        out = Path(description["out"])
        state["snapped_seen_by_client"].append(description["model"])
        out.write_text("{}\n", encoding="utf-8")
        out.with_suffix(".summary.json").write_text("{}", encoding="utf-8")
        return 1 if fail == (out.parent.name, "client") else 0

    def fetch(name, source, output_mount, source_root):
        target = source_root / name
        target.mkdir(parents=True, exist_ok=True)
        return target

    summary = sweep.run_plan(
        plan, run=run, output_mount=mount, work_dir=work, snapped_dir=snapped, source_root=tmp_path / "sources",
        scripts=SCRIPTS, fetch=fetch,
    )
    return summary, calls, state, mount, snapped


def test_a_job_snaps_serves_and_deletes_each_variant_and_serves_the_master_weights_as_they_are(tmp_path):
    plan = sweep.build_plan(CONFIG, "sweep1", sanity=[{"id": "s"}], concurrency=8)
    summary, calls, state, mount, snapped = _job(tmp_path, plan)
    assert summary["passed"] and summary["not_run"] == []
    assert [variant["name"] for variant in summary["variants"]] == CONFIG["jobs"]["sweep1"]
    scripts = [Path(command[1]).name for command in calls]
    assert scripts == ["modal_train_eval.py", "snap_by_kind.py", "modal_train_eval.py", "snap_by_kind.py",
                       "modal_train_eval.py"]
    master = str(tmp_path / "sources" / "runC_master")
    assert state["snapped_seen_by_client"] == [master, str(snapped), str(snapped)]
    snap = calls[1]
    assert snap[snap.index("--source") + 1] == master and snap[snap.index("--bits") + 1:] == ["attention=4"]
    assert snap[snap.index("--default-bits") + 1] == "3" and snap[snap.index("--group-size") + 1] == "64"
    assert snap[snap.index("--calibration") + 1] == "rtn"
    assert calls[3][calls[3].index("--bits") + 1:] == ["o_proj=4", "down_proj=4"]
    client = json.loads(calls[2][2])
    assert client["requests"] == "/tmp/sweep/requests.jsonl" and client["sanity"] == [{"id": "s"}]
    assert client["concurrency"] == 8 and client["revision"] is None
    assert not snapped.exists()                                     # nothing snapped is left on the job's disk
    results = mount / "gate4_mixed_sweep"
    assert sorted(path.name for path in (results / "runC_w4_attn").iterdir()) == [
        "completions.jsonl", "completions.summary.json", "snap_report.json",
    ]  # fmt: skip
    assert not (results / "runC_master_bf16" / "snap_report.json").exists()
    assert json.loads((results / "_jobs" / "sweep1" / "summary.json").read_text(encoding="utf-8")) == summary


def test_a_uniform_snap_passes_its_group_size_and_calibration_and_names_no_kind(tmp_path):
    plan = sweep.build_plan(CONFIG, "stock_cliff_a", sanity=[], concurrency=8)
    summary, calls, state, mount, snapped = _job(tmp_path, plan)
    assert summary["passed"] and [v["calibration"] for v in summary["variants"]] == ["mse", "rtn", "mse"]
    assert [v["group_size"] for v in summary["variants"]] == [64, 32, 32]
    snaps = [command for command in calls if Path(command[1]).name == "snap_by_kind.py"]
    assert [(c[c.index("--group-size") + 1], c[c.index("--calibration") + 1]) for c in snaps] == [
        ("64", "mse"), ("32", "rtn"), ("32", "mse"),
    ]  # fmt: skip
    assert all(command[-1] == "--bits" for command in snaps)                 # every kind at the default width
    assert not any("--calibration-by-kind" in command for command in snaps)  # and at the variant's one calibration
    assert all(variant["calibration_by_kind"] == {} for variant in summary["variants"])
    assert all(command[command.index("--source") + 1] == str(tmp_path / "sources" / "stock") for command in snaps)
    assert (mount / "gate4_mixed_sweep" / "stock_w3_mse_g32" / "snap_report.json").exists()


def test_a_variant_s_calibration_by_kind_reaches_the_snap_before_the_bits(tmp_path):
    clipped = {"gate_proj": "mse", "up_proj": "mse"}
    plan = sweep.build_plan(CONFIG, "stock_attn_down_mse", sanity=[], concurrency=8)
    assert plan["variants"] == [{
        "name": "stock_w4_attn_down_mse", "source": "stock", "bits": {"attention": 4, "down_proj": 4},
        "group_size": 64, "calibration": "rtn", "calibration_by_kind": clipped,
        "suites": ["mmlu_pro_non_math", "dev_math"],
    }]  # fmt: skip
    assert list(plan["sources"]) == ["stock"] and plan["suites"] == CONFIG["suites"]
    # The variant it is read against, with a clipped scale on the two kinds that stay at W3 and nothing else moved.
    planned = sweep.build_plan(CONFIG, "stock_cliff_b", sanity=[], concurrency=8)["variants"]
    plain = next(variant for variant in planned if variant["name"] == "stock_w4_attn_down")
    assert {**plain, "name": "stock_w4_attn_down_mse", "calibration_by_kind": clipped} == plan["variants"][0]
    assert resolve_calibration_by_kind(clipped, "rtn") == {
        kind: "mse" if bits == 3 else "rtn" for kind, bits in resolve_bits_by_kind(plain["bits"], 3).items()
    }

    summary, calls, state, mount, snapped = _job(tmp_path, plan)
    assert summary["passed"] and summary["variants"][0]["calibration_by_kind"] == clipped
    assert [Path(command[1]).name for command in calls] == ["snap_by_kind.py", "modal_train_eval.py"]
    # --bits takes every argument after it, so the kinds with their own calibration are named before it.
    assert calls[0] == [
        "python3", str(SCRIPTS / "snap_by_kind.py"), "--source", str(tmp_path / "sources" / "stock"),
        "--out", str(snapped), "--default-bits", "3", "--group-size", "64", "--calibration", "rtn",
        "--calibration-by-kind", "gate_proj=mse", "up_proj=mse", "--bits", "attention=4", "down_proj=4",
    ]  # fmt: skip
    assert (mount / "gate4_mixed_sweep" / "stock_w4_attn_down_mse" / "snap_report.json").exists()


@pytest.mark.parametrize("stage", ["snap", "client"])
def test_a_job_stops_at_the_first_variant_that_fails_and_still_saves_what_it_has(tmp_path, stage):
    plan = sweep.build_plan(CONFIG, "sweep1", sanity=[], concurrency=8)
    summary, calls, state, mount, snapped = _job(tmp_path, plan, fail=("runC_w4_attn", stage))
    assert not summary["passed"] and summary["not_run"] == ["runC_w4_o_down"]
    assert [variant["passed"] for variant in summary["variants"]] == [True, False]
    served = [Path(command[1]).name for command in calls].count("modal_train_eval.py")
    assert served == (1 if stage == "snap" else 2)                  # a failed snap is not served
    assert not snapped.exists()
    assert (mount / "gate4_mixed_sweep" / "runC_w4_attn" / "snap_report.json").exists()
    assert (mount / "gate4_mixed_sweep" / "_jobs" / "sweep1" / "summary.json").exists()


def test_a_source_that_cannot_be_fetched_ends_the_job_with_a_summary(tmp_path):
    plan = sweep.build_plan(CONFIG, "sweep1", sanity=[], concurrency=8)

    def fetch(name, source, output_mount, source_root):
        raise OSError("the bucket is not mounted")

    summary = sweep.run_plan(
        plan, run=lambda command: 0, output_mount=tmp_path / "outputs", work_dir=tmp_path / "work",
        snapped_dir=tmp_path / "snapped", source_root=tmp_path / "sources", fetch=fetch,
    )
    assert not summary["passed"] and "the bucket is not mounted" in summary["variants"][0]["error"]
    assert summary["not_run"] == ["runC_w4_attn", "runC_w4_o_down"]


def test_a_bucket_source_is_copied_once_from_the_mount(tmp_path):
    mount = tmp_path / "outputs"
    (mount / "checkpoints" / "runC_master_bf16").mkdir(parents=True)
    (mount / "checkpoints" / "runC_master_bf16" / "config.json").write_text("{}", encoding="utf-8")
    source = CONFIG["sources"]["runC_master"]
    first = sweep.fetch_source("runC_master", source, mount, tmp_path / "sources")
    assert first == tmp_path / "sources" / "runC_master" and (first / "config.json").exists()
    (mount / "checkpoints" / "runC_master_bf16" / "config.json").unlink()
    assert sweep.fetch_source("runC_master", source, mount, tmp_path / "sources") == first   # not copied again


def _requests(tmp_path):
    requests = tmp_path / "requests.jsonl"
    requests.write_text('{"id": "dev_math::1"}\n{"id": "mmlu_pro_non_math::2"}\n', encoding="utf-8")
    return requests


def test_the_default_is_a_dry_run_that_sends_nothing(monkeypatch, tmp_path, capsys):
    hf = FakeHF()
    code = sweep.main(["--bucket", BUCKET, "--job", "sweep2", "--requests", str(_requests(tmp_path))], run_cli=hf)
    out = capsys.readouterr().out
    assert code == 0 and hf.calls == []
    assert "4 variants (runC_w4_attn_down, runC_w4_mlp, runC_w4_all, stock_w4_ptq_g64), 2 requests each" in out
    assert "rtx-pro-6000 for at most 2h: $5.50" in out and "--dry-run" in out
    requests = str(_requests(tmp_path))
    assert sweep.main(["--bucket", BUCKET, "--job", "stock_attn_down_mse", "--requests", requests], run_cli=hf) == 0
    assert "1 variants (stock_w4_attn_down_mse), 2 requests each" in capsys.readouterr().out and hf.calls == []
    for bad in (["--job", "sweep9"], ["--timeout", "3h"]):
        with pytest.raises(SystemExit):
            sweep.main(["--bucket", BUCKET, "--job", "sweep1", "--requests", str(_requests(tmp_path)), *bad],
                       run_cli=hf)
    # A requests file of other suites than the job's is refused: the retention job answers IFEval and BFCL.
    with pytest.raises(SystemExit, match="answers .'ifeval', 'bfcl_tool_use'."):
        sweep.main(["--bucket", BUCKET, "--job", "stock_w4_ret", "--requests", str(_requests(tmp_path))], run_cli=hf)
    other = tmp_path / "retention.jsonl"
    other.write_text('{"id": "ifeval::1"}\n{"id": "bfcl_tool_use::2"}\n', encoding="utf-8")
    assert sweep.main(["--bucket", BUCKET, "--job", "stock_w4_ret", "--requests", str(other)], run_cli=hf) == 0
    assert "1 variants (stock_w4_ptq_g64_ifeval_bfcl), 2 requests each" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="holds the suites"):
        sweep.main(["--bucket", BUCKET, "--job", "sweep1", "--requests", str(other)], run_cli=hf)
    # The requests pass the generation runner's check of what may leave this machine.
    def refuse(path):
        raise ValueError(f"{path} is under reference/, which is never uploaded")

    monkeypatch.setattr(sweep.vllm_jobs, "require_uploadable", refuse)
    with pytest.raises(SystemExit, match="never uploaded"):
        sweep.main(["--bucket", BUCKET, "--job", "sweep1", "--requests", str(_requests(tmp_path))], run_cli=hf)
    assert hf.calls == []


def _submit_setup(monkeypatch, tmp_path):
    monkeypatch.setattr(sweep.shutil, "which", lambda name: "/usr/bin/hf")
    monkeypatch.setattr(sweep.jobs, "tracked_changes", lambda: [])
    monkeypatch.setattr(sweep.jobs, "build_checkout_archive", lambda destination: (
        destination.parent.mkdir(parents=True, exist_ok=True), destination.write_bytes(b"archive"),
        {"files": 3, "bytes": 7, "sha256": "ab" * 32},
    )[2])
    monkeypatch.setattr(sweep.time, "sleep", lambda seconds: None)
    return [
        "--bucket", BUCKET, "--job", "sweep1", "--requests", str(_requests(tmp_path)),
        "--stage-dir", str(tmp_path / "stage"), "--log-dir", str(tmp_path / "logs"),
        "--out-dir", str(tmp_path / "out"),
    ]  # fmt: skip


def test_submit_and_wait_uploads_to_the_private_bucket_and_collects_every_variant(monkeypatch, tmp_path, capsys):
    base = _submit_setup(monkeypatch, tmp_path)
    variants = [{"name": name, "passed": True, "seconds": 500.0} for name in CONFIG["jobs"]["sweep1"]]
    hf = FakeHF(summary={"job": "sweep1", "passed": True, "variants": variants})
    assert sweep.main([*base, "--submit", "--wait"], run_cli=hf) == 0
    verbs = hf.verbs()
    assert verbs[0] == "buckets info" and verbs.index("buckets cp") < verbs.index("jobs run")
    uploads = [command[4] for command in hf.calls[: verbs.index("jobs run")] if command[1:3] == ["buckets", "cp"]]
    remote = f"hf://buckets/{BUCKET}/gate4_mixed_sweep/_jobs/sweep1"
    assert uploads == [f"{remote}/edgethink_checkout.tar.gz", f"{remote}/requests.jsonl", f"{remote}/plan.json"]
    plan = json.loads((tmp_path / "stage" / "sweep1_plan.json").read_text(encoding="utf-8"))
    assert [variant["name"] for variant in plan["variants"]] == CONFIG["jobs"]["sweep1"]
    assert not any("--namespace" in command for command in hf.calls) and "jobs cancel" not in verbs
    for name in CONFIG["jobs"]["sweep1"]:
        assert (tmp_path / "out" / name / "completions.jsonl").exists()
        assert (tmp_path / "out" / name / "snap_report.json").exists() == (name != "runC_master_bf16")
    report = json.loads((tmp_path / "logs" / "hf_sweep_sweep1.json").read_text(encoding="utf-8"))
    assert report["passed"] and report["stage"] == "COMPLETED" and report["still_active"] == []
    assert report["cost"] == {"flavor": "rtx-pro-6000", "running_seconds": 1200, "dollars_per_hour": 2.75,
                              "dollars": 0.9167}
    assert (tmp_path / "logs" / "hf_sweep_sweep1.log").read_text(encoding="utf-8") == "the job's log\n"
    assert "HF_TOKEN=" not in capsys.readouterr().out


def test_nothing_is_uploaded_to_a_bucket_that_is_not_private_and_a_job_that_hangs_is_cancelled(monkeypatch, tmp_path):
    base = _submit_setup(monkeypatch, tmp_path)
    public = FakeHF(private=False)
    assert sweep.main([*base, "--submit", "--wait"], run_cli=public) == 2
    assert public.verbs() == ["buckets info"]

    ticks = iter(range(0, 10**9, 4000))
    monkeypatch.setattr(sweep.time, "monotonic", lambda: next(ticks))
    hanging = FakeHF(stages=("RUNNING",))
    assert sweep.main([*base, "--submit", "--wait"], run_cli=hanging) == 1
    assert "jobs cancel" in hanging.verbs()                         # no summary, and the job did not end by itself
    report = json.loads((tmp_path / "logs" / "hf_sweep_sweep1.json").read_text(encoding="utf-8"))
    assert not report["passed"] and report["cancelled"] is True and report["summary"] is None
