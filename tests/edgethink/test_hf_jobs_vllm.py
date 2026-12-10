"""CPU tests of the Hugging Face Jobs generation runner, the prompted-conciseness baseline and the MMLU-Pro
failure diagnostic.

No job is submitted and no model is loaded: the ``hf`` CLI is a stand-in that records every command.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import concise_baseline  # noqa: E402
import hf_jobs_vllm as runner  # noqa: E402
import mmlu_failure_diagnostic  # noqa: E402
import run_retention_eval  # noqa: E402
from evaluation.prompting import CONCISE_MATH_INSTRUCTION, MATH_ANSWER_INSTRUCTION  # noqa: E402

BUCKET = "someone/edgethink-runs"
JOB_ID = "c" * 24
SHA = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"


class FakeHF:
    """Stands in for the `hf` CLI: records every command and answers from a script of job stages."""

    def __init__(self, *, private=True, stages=("RUNNING", "COMPLETED"), fail=(), summary=None, active="[]"):
        self.calls: list[list[str]] = []
        self.private, self.fail, self.active = private, set(fail), active
        self.stages = list(stages)
        self.summary = {"passed": True, "tokens_per_second": 5000.0} if summary is None else summary
        self.cancelled: list[str] = []

    def _reply(self, returncode=0, stdout="", stderr=""):
        return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    def __call__(self, command):
        command = list(command)
        self.calls.append(command)
        verb = " ".join(command[1:3])
        if verb in self.fail:
            return self._reply(1, stderr=f"{verb} refused")
        if verb == "buckets info":
            return self._reply(stdout=json.dumps({"id": command[3], "private": self.private}))
        if verb == "buckets cp":
            source, target = command[3], command[4]
            if source.startswith("hf://"):
                if source.endswith("completions.summary.json") and self.summary == "missing":
                    return self._reply(1, stderr="404")
                text = json.dumps(self.summary) if source.endswith(".json") else "a line\n"
                Path(target).write_text(text, encoding="utf-8")
            return self._reply()
        if verb == "jobs run":
            return self._reply(stdout=json.dumps({"id": JOB_ID, "name": command[5]}))
        if verb == "jobs inspect":
            stage = self.stages.pop(0) if len(self.stages) > 1 else self.stages[0]
            if stage is None:
                return self._reply(1, stderr="502")
            record = {
                "id": command[3], "flavor": "rtx-pro-6000", "status": {"stage": stage},
                "durations": {"running_secs": 720},
            }  # fmt: skip
            return self._reply(stdout=json.dumps([record]))
        if verb == "jobs cancel":
            self.cancelled.append(command[3])
            return self._reply()
        if verb == "jobs logs":
            return self._reply(stdout=f"log of {command[3]}\n")
        if verb == "jobs ls":
            return self._reply(stdout=self.active)
        raise AssertionError(f"unexpected command {command}")

    def verbs(self):
        return [" ".join(command[1:3]) for command in self.calls]


@pytest.fixture
def requests_file(tmp_path):
    path = tmp_path / "requests.jsonl"
    rows = [
        {"id": f"dev_math::{n}", "prompt": "<bos>x", "prompt_tokens": 2, "max_tokens": 8, "seed": n}
        for n in range(3)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _arguments(requests_file, tmp_path, *extra):
    return [
        "--bucket", BUCKET, "--run", "concise_bf16", "--model", "google/gemma-4-E4B-it", "--revision", SHA,
        "--requests", str(requests_file), "--flavor", "rtx-pro-6000",
        "--stage-dir", str(tmp_path / "stage"), "--log-dir", str(tmp_path / "logs"),
        "--out-dir", str(tmp_path / "out"),
        *extra,
    ]  # fmt: skip


def _submit_setup(monkeypatch, *, dirty=()):
    monkeypatch.setattr(runner.shutil, "which", lambda name: "/usr/bin/hf")
    monkeypatch.setattr(runner.jobs, "tracked_changes", lambda: list(dirty))
    packed = {"files": 7, "bytes": 123, "sha256": "f" * 64, "skipped_links": [], "path": "x"}
    monkeypatch.setattr(runner.jobs, "build_checkout_archive", lambda archive: packed)
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)


def test_the_job_mounts_only_the_private_bucket_and_runs_the_shared_client():
    command = runner.generation_job_command(bucket=BUCKET, run="concise_bf16", flavor="rtx-pro-6000")
    assert command[:-1] == [
        "hf", "jobs", "run", "--dry-run",
        "--name", "edgethink-vllm-concise_bf16",
        "--flavor", "rtx-pro-6000",
        "--timeout", "2h",
        "--secrets", "HF_TOKEN",
        "-e", "HF_HOME=/tmp/hf",
        "-v", "hf://buckets/someone/edgethink-runs:/outputs",
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        "--",
        "bash", "-lc",
    ]  # fmt: skip
    assert command[-1] == (
        "mkdir -p /tmp/edgethink /tmp/generation && "
        "tar -xzf /outputs/code/edgethink_checkout.tar.gz -C /tmp/edgethink && "
        "cp /outputs/generation/concise_bf16/requests.jsonl /outputs/generation/concise_bf16/job.json "
        "/tmp/generation/ && "
        'python3 /tmp/edgethink/scripts/edgethink/modal_train_eval.py "$(cat /tmp/generation/job.json)"; code=$?; '
        "cp /tmp/generation/completions* /outputs/generation/concise_bf16/; exit $code"
    )
    # The image has no bare `python`, and the job never runs under another namespace than the user's own.
    assert " python " not in command[-1] and "--namespace" not in command
    assert runner.generation_job_command(bucket=BUCKET, run="r", submit=True)[3] == "--detach"
    assert (REPO_ROOT / runner.CLIENT_SCRIPT.removeprefix(runner.REMOTE_REPO + "/")).is_file()

    served = runner.generation_shell_command("gate5", bucket_model="checkpoints/qad_w3_g64_v4_epoch1")
    assert "cp -r /outputs/checkpoints/qad_w3_g64_v4_epoch1 /tmp/model && python3 " in served
    for bad in ("/etc", "../x", "a/../../b", "C:/x"):
        with pytest.raises(ValueError, match="relative to the bucket"):
            runner.generation_shell_command("gate5", bucket_model=bad)
    for bad in ("", "Has Space", "UPPER", "a/b", "x" * 49):
        with pytest.raises(ValueError, match="--run must be"):
            runner.job_name(bad)
    with pytest.raises(ValueError, match="two-hour limit"):
        runner.generation_job_command(bucket=BUCKET, run="r", timeout="3h")
    with pytest.raises(ValueError):
        runner.generation_job_command(bucket="edgethink-runs", run="r")


def test_the_job_description_is_what_the_client_reads_on_the_jobs_own_disk():
    sanity = [{"id": "sanity/capital", "prompt": "<bos>x", "prompt_tokens": 2, "max_tokens": 8, "seed": 0}]
    description = runner.job_description(
        run="concise_bf16", model="google/gemma-4-E4B-it", revision=SHA, sanity=sanity, concurrency=96
    )
    assert description == {
        "model": "google/gemma-4-E4B-it", "revision": SHA, "requests": "/tmp/generation/requests.jsonl",
        "out": "/tmp/generation/completions.jsonl", "sanity": sanity, "concurrency": 96,
    }  # fmt: skip
    # The files the client writes beside `out` are the ones the job copies back and the runner downloads.
    out = Path(description["out"])
    written = {out.name, out.with_suffix(".summary.json").name, out.with_suffix(".server.log").name}
    assert written == set(runner.RESULT_FILES)
    assert all(name.startswith("completions") for name in runner.RESULT_FILES)


def test_a_dry_run_starts_nothing_and_bad_requests_are_refused(monkeypatch, capsys, requests_file, tmp_path):
    def no_process(*args, **kwargs):
        raise AssertionError("a dry run must not start a process")

    monkeypatch.setattr(subprocess, "run", no_process)
    base = _arguments(requests_file, tmp_path)
    assert runner.main(base, run_cli=no_process) == 0
    printed = capsys.readouterr().out
    assert "3 requests, 0 sanity prompts; rtx-pro-6000 for at most 2h: $5.50" in printed
    assert "hf jobs run --dry-run" in printed and "--detach" not in printed

    sealed = REPO_ROOT / "reference" / "sealed_requests_under_test.jsonl"
    with pytest.raises(ValueError, match="never uploaded"):
        runner.require_uploadable(sealed) if sealed.is_file() else runner.require_uploadable(
            _touch(monkeypatch, tmp_path), repo=tmp_path
        )
    refusals = [
        [*base, "--wait"],
        [*base, "--timeout", "3h"],
        [*base, "--bucket-model", "checkpoints/x"],
        [argument for argument in base if argument not in ("--revision", SHA)],
        [str(tmp_path / "absent.jsonl") if argument == str(requests_file) else argument for argument in base],
    ]
    for arguments in refusals:
        with pytest.raises(SystemExit):
            runner.main(arguments, run_cli=no_process)
    monkeypatch.setattr(runner.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="hf` CLI is not on PATH"):
        runner.main([*base, "--submit"], run_cli=no_process)


def _touch(monkeypatch, root: Path) -> Path:
    path = root / "reference" / "sealed.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("{}\n", encoding="utf-8")
    return path


def test_submit_and_wait_uploads_runs_collects_and_leaves_no_job(monkeypatch, capsys, requests_file, tmp_path):
    _submit_setup(monkeypatch)
    hf = FakeHF(stages=["SCHEDULING", "RUNNING", "COMPLETED"])
    assert runner.main(_arguments(requests_file, tmp_path, "--submit", "--wait"), run_cli=hf) == 0
    verbs = hf.verbs()
    # The bucket is read back as private before anything is uploaded, and everything is in before the job starts.
    assert verbs[:5] == ["buckets info", "buckets cp", "buckets cp", "buckets cp", "jobs run"]
    uploads = [call[4] for call in hf.calls[1:4]]
    assert uploads == [
        "hf://buckets/someone/edgethink-runs/code/edgethink_checkout.tar.gz",
        "hf://buckets/someone/edgethink-runs/generation/concise_bf16/requests.jsonl",
        "hf://buckets/someone/edgethink-runs/generation/concise_bf16/job.json",
    ]
    described = json.loads((tmp_path / "stage" / "concise_bf16_job.json").read_text(encoding="utf-8"))
    assert described["model"] == "google/gemma-4-E4B-it" and described["revision"] == SHA
    submitted = hf.calls[4]
    assert submitted[3] == "--detach" and "--json" in submitted[: submitted.index("--")]
    assert hf.cancelled == []                                                 # it ended by itself
    assert verbs[-1] == "jobs ls" and verbs.index("jobs logs") > verbs.index("jobs run")
    assert (tmp_path / "logs" / "hf_vllm_concise_bf16.log").read_text() == f"log of {JOB_ID}\n"
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == sorted(runner.RESULT_FILES)
    report = json.loads((tmp_path / "logs" / "hf_vllm_concise_bf16.json").read_text(encoding="utf-8"))
    assert report["passed"] is True and report["stage"] == "COMPLETED" and report["still_active"] == []
    assert report["cost"] == {
        "flavor": "rtx-pro-6000", "running_seconds": 720, "dollars_per_hour": 2.75, "dollars": 0.55,
    }  # fmt: skip
    printed = capsys.readouterr().out
    assert "HF_TOKEN=" not in printed and re.search(r"hf_[A-Za-z0-9]{20,}", printed) is None


@pytest.mark.parametrize(
    "hf, code, cancelled",
    [
        (FakeHF(stages=["RUNNING", "ERROR"]), 1, []),                         # a failed job is not cancelled twice
        (FakeHF(summary={"passed": False, "error": "sanity"}), 1, []),        # ended, but the client did not pass
        (FakeHF(summary="missing"), 1, []),                                   # ended without a summary
        (FakeHF(stages=[None]), 1, [JOB_ID]),                                 # unreadable: cancelled
        (FakeHF(active=json.dumps([{"id": "d" * 24, "name": "edgethink-vllm-concise_bf16"}])), 1, []),
        (FakeHF(active=json.dumps([{"id": "e" * 24, "name": "edgethink-vllm-another"}])), 0, []),
        (FakeHF(fail=["jobs ls"]), 1, []),                                    # no clean list, no clean bill
    ],
)
def test_a_run_passes_only_when_the_job_and_the_client_passed_and_nothing_is_left(
    monkeypatch, requests_file, tmp_path, hf, code, cancelled
):
    _submit_setup(monkeypatch)
    assert runner.main(_arguments(requests_file, tmp_path, "--submit", "--wait"), run_cli=hf) == code
    assert hf.cancelled == cancelled


def test_nothing_is_uploaded_to_a_bucket_that_is_not_private_and_a_dirty_tree_is_refused(
    monkeypatch, capsys, requests_file, tmp_path
):
    _submit_setup(monkeypatch)
    arguments = _arguments(requests_file, tmp_path, "--submit", "--wait")
    for hf in (FakeHF(private=False), FakeHF(private=None), FakeHF(fail=["buckets info"])):
        assert runner.main(arguments, run_cli=hf) == 2
        assert hf.verbs() == ["buckets info"]
    assert "stopped before the job was submitted" in capsys.readouterr().out
    hf = FakeHF(fail=["buckets cp"])
    assert runner.main(arguments, run_cli=hf) == 2 and "jobs run" not in hf.verbs()
    hf = FakeHF(fail=["jobs run"])
    assert runner.main(arguments, run_cli=hf) == 3 and "jobs inspect" not in hf.verbs()

    _submit_setup(monkeypatch, dirty=[" M scripts/edgethink/hf_jobs_vllm.py"])
    with pytest.raises(SystemExit, match="differ from HEAD"):
        runner.main(arguments, run_cli=FakeHF())


def test_the_wait_cancels_the_job_on_a_timeout_and_on_an_interrupt():
    ticks = iter(range(0, 100_000, 400))
    hf = FakeHF(stages=["RUNNING"])
    outcome = runner.wait_for_job(
        JOB_ID, timeout_seconds=1000, run_cli=hf, sleep=lambda s: None, clock=lambda: next(ticks),
        log=lambda line: None,
    )  # fmt: skip
    assert "no end after 1000 s" in outcome["reason"] and hf.cancelled == [JOB_ID] and outcome["cancelled"] is True

    for error in (KeyboardInterrupt, RuntimeError):
        hf = FakeHF(stages=["RUNNING"])

        def interrupted(seconds, error=error):
            raise error()

        with pytest.raises(error):
            runner.wait_for_job(JOB_ID, timeout_seconds=3600, run_cli=hf, sleep=interrupted, log=lambda line: None)
        assert hf.cancelled == [JOB_ID]


def test_job_cost_reads_the_running_seconds_at_the_listed_price():
    record = {"flavor": "h200", "durations": {"running_secs": 1800}}
    assert runner.job_cost(record)["dollars"] == 2.5
    assert runner.job_cost({"flavor": "l4x1", "durations": {"running_secs": 60}})["dollars"] is None
    assert runner.job_cost(None) == {
        "flavor": None, "running_seconds": None, "dollars_per_hour": None, "dollars": None,
    }  # fmt: skip


# ---------------------------------------------------------------------------
# The prompted-conciseness baseline
# ---------------------------------------------------------------------------

ITEMS = [
    {"id": "m1", "problem": "What is 2 + 2?", "answer": "4"},
    {"id": "m2", "problem": "What is 3 + 4? ", "answer": "7"},
    {"id": "m3", "problem": "What is 5 * 5?", "answer": "25"},
]


def _completion(item_id: str, answer: str, tokens: int, *, truncated: bool = False) -> dict:
    text = f"<|channel>thought\nWorking through it.<channel|>The result is \\boxed{{{answer}}}.<turn|>"
    return {
        "id": f"dev_math::{item_id}", "text": text, "num_tokens": tokens, "truncated": truncated,
        "token_ids": list(range(tokens)), "prompt_tokens_match": True,
    }  # fmt: skip


def test_the_concise_request_is_the_plain_one_with_one_sentence_added():
    assert CONCISE_MATH_INSTRUCTION == f"Be concise and avoid unnecessary repetition. {MATH_ANSWER_INSTRUCTION}"
    concise = concise_baseline.build_requests(ITEMS)
    plain = run_retention_eval.build_requests("dev_math", ITEMS)
    assert [request.id for request in concise] == [request.id for request in plain]
    for ours, theirs in zip(concise, plain):
        assert ours.thinking is theirs.thinking is True and ours.tools is None
        added = "Be concise and avoid unnecessary repetition. "
        assert ours.messages[0]["content"].replace(added, "") == theirs.messages[0]["content"]
        assert ours.messages[0]["content"].endswith(f"\n\n{CONCISE_MATH_INSTRUCTION}")


def test_concise_score_counts_budgets_and_pairs_with_the_plain_run(tmp_path):
    completions = tmp_path / "completions.jsonl"
    rows = [_completion("m1", "4", 900), _completion("m2", "7", 3000), _completion("m3", "24", 8192, truncated=True)]
    completions.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    plain = tmp_path / "plain"
    plain.mkdir()
    plain_items = [
        {"id": "m1", "correct": False, "num_tokens": 4000},
        {"id": "m2", "correct": True, "num_tokens": 2000},
        {"id": "m3", "correct": False, "num_tokens": 6000},
    ]
    (plain / "reports.json").write_text(json.dumps({"dev_math": {"items": plain_items}}), encoding="utf-8")

    summary, report = concise_baseline.score(ITEMS, completions, label="toy", plain=plain, enforce_size=False)
    assert [row["correct"] for row in report["items"]] == [True, True, False]
    assert summary["accuracy"] == pytest.approx(2 / 3) and summary["n"] == 3
    assert summary["accuracy_within_tokens"] == {"1024": pytest.approx(1 / 3), "2048": pytest.approx(1 / 3)}
    assert summary["mean_tokens"] == pytest.approx((900 + 3000 + 8192) / 3)
    assert summary["tokens_per_correct"] == pytest.approx((900 + 3000 + 8192) / 2)
    assert summary["generation"]["truncation_rate"] == pytest.approx(1 / 3)
    assert summary["thought_opened_twice_in_a_row"] == 0
    paired = summary["vs_plain_prompt"]
    assert paired["plain_accuracy"] == pytest.approx(1 / 3) and paired["plain_mean_tokens"] == 4000
    assert paired["plain_accuracy_within_tokens"] == {"1024": 0.0, "2048": pytest.approx(1 / 3)}
    assert paired["accuracy"]["difference"] == pytest.approx(1 / 3)
    assert paired["accuracy"]["arm_only_correct"] == 1 and paired["accuracy"]["baseline_only_correct"] == 0
    assert paired["mean_tokens_ratio"] == pytest.approx((900 + 3000 + 8192) / 3 / 4000)

    # A plain run over other items is not a paired control.
    (plain / "reports.json").write_text(json.dumps({"dev_math": {"items": plain_items[:2]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="not the ones scored here"):
        concise_baseline.score(ITEMS, completions, label="toy", plain=plain, enforce_size=False)
    # A missing completion is an error, not a smaller suite.
    completions.write_text("".join(json.dumps(row) + "\n" for row in rows[:2]), encoding="utf-8")
    with pytest.raises(KeyError, match="is missing"):
        concise_baseline.score(ITEMS, completions, label="toy", enforce_size=False)


# ---------------------------------------------------------------------------
# The MMLU-Pro failure diagnostic
# ---------------------------------------------------------------------------


def _scored_run(directory: Path, rows: list[dict]) -> Path:
    """A scored run holding only the MMLU-Pro suite. A row is ``id, correct, tokens`` plus optional overrides."""
    directory.mkdir(parents=True)
    items, lines = [], []
    for row in rows:
        predicted = row.get("predicted", "A" if row["correct"] else "B")
        items.append(
            {"id": row["id"], "subject": "law", "predicted": predicted, "valid_format": predicted is not None,
             "correct": row["correct"], "mode_compliant": True}
        )  # fmt: skip
        ids = row.get("token_ids", list(range(row["tokens"])))
        lines.append(
            {"id": f"mmlu_pro_non_math::{row['id']}", "text": f"reasoning of {row['id']}. The answer is (B)",
             "num_tokens": len(ids), "truncated": row.get("truncated", False), "token_ids": ids}
        )  # fmt: skip
    (directory / "reports.json").write_text(json.dumps({"mmlu_pro_non_math": {"items": items}}), encoding="utf-8")
    (directory / "completions.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return directory


def test_mmlu_failures_are_sorted_by_length_format_and_repetition_against_the_teacher(tmp_path):
    names = [f"q{n}" for n in range(10)]
    # The teacher: nine completions of 100 to 900 tokens and one of 1,000, none repeating anything.
    teacher = _scored_run(
        tmp_path / "bf16",
        [{"id": name, "correct": name != "q5", "tokens": 100 * (index + 1)} for index, name in enumerate(names)],
    )
    looping = [1, 2, 3, 4, 5, 6, 7, 8] * 40                                  # 320 tokens, nearly all repeated
    run = _scored_run(
        tmp_path / "run",
        [
            {"id": "q0", "correct": True, "tokens": 5000},                        # correct: not a failure
            {"id": "q1", "correct": False, "tokens": 8192, "truncated": True},
            {"id": "q2", "correct": False, "tokens": 300, "predicted": None},
            {"id": "q3", "correct": False, "tokens": 1001},                       # longer than the teacher's 90%
            {"id": "q4", "correct": False, "tokens": 320, "token_ids": looping},
            {"id": "q5", "correct": False, "tokens": 400},                        # short; the teacher misses it too
            {"id": "q6", "correct": False, "tokens": 1000},                       # at the limit, not above it
            {"id": "q7", "correct": True, "tokens": 200},
            {"id": "q8", "correct": True, "tokens": 200},
            {"id": "q9", "correct": True, "tokens": 200},
        ],
    )
    report = mmlu_failure_diagnostic.diagnose(run, teacher, sample_size=4, seed=7, gold={"q1": "A"})
    assert report["rambling_above"] == {"tokens": 1000, "repeated_share": 0.0}
    assert report["accuracy"] == 0.4 and report["bf16_accuracy"] == 0.9
    modes = {entry["id"]: entry["mode"] for entry in report["failures"]}
    assert modes == {
        "q1": "truncated", "q2": "format", "q3": "rambling_reasoning", "q4": "rambling_reasoning",
        "q5": "concise_miss", "q6": "concise_miss",
    }  # fmt: skip
    everything = report["all_failures"]
    assert everything["n"] == 6 and everything["bf16_also_wrong"] == 1
    assert everything["by_mode"] == {"truncated": 1, "format": 1, "rambling_reasoning": 2, "concise_miss": 2}
    assert everything["by_mode_where_bf16_was_correct"]["concise_miss"] == 1
    assert next(entry for entry in report["failures"] if entry["id"] == "q1")["gold"] == "A"

    sample = report["sample"]
    assert sample["n"] == 4 and all(entry["completion_end"].endswith("The answer is (B)") for entry in sample["items"])
    again = mmlu_failure_diagnostic.diagnose(run, teacher, sample_size=4, seed=7)
    assert [entry["id"] for entry in again["sample"]["items"]] == [entry["id"] for entry in sample["items"]]
    draws = [mmlu_failure_diagnostic.diagnose(run, teacher, sample_size=4, seed=seed) for seed in range(8)]
    other = {tuple(entry["id"] for entry in draw["sample"]["items"]) for draw in draws}
    assert len(other) > 1                                                     # the seed chooses the sample
    assert "| q" in mmlu_failure_diagnostic.markdown(report)

    with pytest.raises(ValueError, match="is not a failure"):
        mmlu_failure_diagnostic.failure_mode({"id": "q0", "correct": True}, {}, report["rambling_above"])
    smaller = _scored_run(tmp_path / "smaller", [{"id": "q0", "correct": True, "tokens": 10}])
    with pytest.raises(ValueError, match="did not score the same items"):
        mmlu_failure_diagnostic.diagnose(run, smaller)
