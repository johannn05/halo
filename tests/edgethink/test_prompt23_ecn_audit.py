"""CPU tests for the open-weights ECN auditor: verdict parsing, the frozen gate, pruning and the job bundle."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import ecn_audit as audit  # noqa: E402
import ecn_audit_job as job  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402

pytestmark = pytest.mark.cpu
A, B, C = audit.STRATUM_A, audit.STRATUM_B, audit.STRATUM_C
PREFIX, END = "<|channel>thought\n", "<channel|>"


def reply(verdict: str, derived: bool = True, error: bool = False, **extra) -> str:
    return json.dumps({"verdict": verdict, "answer_derived": derived, "error_before_cut": error,
                       "rationale": "r", **extra})  # fmt: skip


def accepted(label: str = audit.SUFFICIENT) -> dict:
    return {"label": label}


# ---------------------------------------------------------------------------
# The frozen protocol
# ---------------------------------------------------------------------------


def test_protocol_is_the_frozen_one():
    assert audit.protocol_sha256() == "a12422931d374ef3d2b3f36d0a7df5f46663e74677f45369ed92b4ae198fd44e"


def test_protocol_digest_covers_prompt_thresholds_and_sampling(monkeypatch):
    frozen = audit.protocol_sha256()
    for owner, name, value in (
        (audit, "MIN_PRECISION", 0.8), (audit, "MIN_ACCEPTED", 1), (audit, "SYSTEM_PROMPT", "be lenient"),
        (job, "AUDITOR_REVISION", "0" * 40), (job, "SAMPLING", {**job.SAMPLING, "temperature": 0.7}),
    ):  # fmt: skip
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, value)
            assert audit.protocol_sha256() != frozen, name


def test_the_auditor_is_greedy_and_unguided():
    body = job.chat_body({"id": "t", "messages": [{"role": "user", "content": "x"}], "stratum": A})
    assert body["temperature"] == 0.0 and body["model"] == job.SERVED_NAME
    assert not {"guided_json", "response_format", "structured_outputs", "extra_body"} & set(body)
    assert "stratum" not in body and "id" not in body
    command = job.serve_command(job.AUDITOR_MODEL, job.AUDITOR_REVISION)
    assert command[:3] == ["vllm", "serve", "openai/gpt-oss-120b"] and job.AUDITOR_REVISION in command


def test_response_record_drops_reasoning_text():
    payload = {"choices": [{"message": {"content": "{}", "reasoning_content": "secret"}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 7, "completion_tokens": 3}}  # fmt: skip
    record = job.response_record({"id": "t"}, payload)
    assert record == {"id": "t", "content": "{}", "finish_reason": "stop", "prompt_tokens": 7, "completion_tokens": 3}


def test_prompt_shows_only_the_trace_before_the_cut():
    text = "step one. step two. SECRET TAIL"
    requests = audit.audit_requests(
        [{"id": "p/g0", "stratum": A, "gold": "4", "candidate_cut_char": 19},
         {"id": "p/g1", "stratum": A, "gold": "4", "candidate_cut_char": None}],
        {"p/g0": text, "p/g1": text}, {"p/g0": "What is 2+2?", "p/g1": "What is 2+2?"},
    )  # fmt: skip
    assert [request["id"] for request in requests] == ["p/g0"]
    user = requests[0]["messages"][1]["content"]
    assert "step two." in user and "SECRET" not in user and "CORRECT FINAL ANSWER: 4" in user
    assert requests[0]["messages"][0]["content"] == audit.SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Strict parsing and abstention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label", audit.LABELS)
def test_parser_accepts_each_label(label):
    assert audit.parse_auditor_verdict(reply(label, derived=label == audit.SUFFICIENT))["label"] == label


def test_parser_accepts_one_code_fence():
    assert audit.parse_auditor_verdict(f"```json\n{reply(audit.WRONG)}\n```")["label"] == audit.WRONG


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (None, "empty reply"),
        ("   ", "empty reply"),
        ("The verdict is sufficient.", "not one JSON object"),
        (f"Sure! {reply('sufficient')}", "not one JSON object"),
        (f"{reply('sufficient')}\n{reply('wrong')}", "not one JSON object"),
        ("[1, 2]", "wrong keys"),
        (json.dumps({"verdict": "sufficient"}), "wrong keys"),
        (reply("sufficient", confidence=0.9), "wrong keys"),
        (reply("Sufficient"), "unknown verdict"),
        (reply("probably sufficient"), "unknown verdict"),
        (json.dumps({"verdict": "wrong", "answer_derived": "no", "error_before_cut": True, "rationale": ""}),
         "a flag is not a boolean"),
        (reply("sufficient", derived=False), "sufficient contradicts its own flags"),
        (reply("sufficient", error=True), "sufficient contradicts its own flags"),
    ],
)  # fmt: skip
def test_parser_abstains(content, reason):
    assert audit.parse_auditor_verdict(content) == {"label": audit.ABSTAIN, "abstain_reason": reason}


def test_truncated_and_failed_replies_are_abstentions(tmp_path):
    path = tmp_path / "responses.jsonl"
    rows = [
        {"id": "a", "content": reply("sufficient"), "finish_reason": "stop"},
        {"id": "b", "content": reply("sufficient"), "finish_reason": "length"},
        {"id": "c", "content": None, "error": "TimeoutError"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    parsed = audit.read_auditor_responses(path)
    assert [parsed[key]["label"] for key in "abc"] == [audit.SUFFICIENT, audit.ABSTAIN, audit.ABSTAIN]


# ---------------------------------------------------------------------------
# Human verdicts are read, never written
# ---------------------------------------------------------------------------

PACK = """# pack
### a1. `p/1/g0`
text
Reviewer verdict: {first} (sufficient derivation / mention only / wrong)
### c2. `q/2/g3`
Reviewer verdict: {second}
"""


def test_blank_pack_raises_with_every_missing_trace():
    with pytest.raises(audit.MissingHumanVerdicts) as caught:
        audit.parse_human_verdicts(PACK.format(first="___", second=""))
    assert caught.value.missing == ["p/1/g0", "q/2/g3"]


def test_filled_pack_is_read():
    verdicts = audit.parse_human_verdicts(PACK.format(first="**Sufficient derivation**", second="mention only"))
    assert verdicts == {"p/1/g0": audit.SUFFICIENT, "q/2/g3": audit.MENTION_ONLY}


@pytest.mark.parametrize("text", ["sufficient?", "yes", "sufficient derivation / wrong", "ok (AI triage: sufficient)"])
def test_anything_but_one_of_the_three_verdicts_is_missing(text):
    with pytest.raises(audit.MissingHumanVerdicts):
        audit.parse_human_verdicts(PACK.format(first=text, second="wrong"))


@pytest.mark.skipif(not audit.HUMAN_PACK.exists(), reason="the review pack is local, not tracked")
def test_status_of_the_real_pack_agrees_with_its_text():
    text = audit.HUMAN_PACK.read_text(encoding="utf-8")
    blank = sum(line.startswith("Reviewer verdict: ___") for line in text.splitlines())
    status = audit.human_status()
    assert status["filled"] is (blank == 0)
    if blank:
        assert status["missing"] >= blank


def test_pilot_cannot_be_scored_without_human_verdicts(tmp_path, monkeypatch):
    pack = tmp_path / "pack.md"
    pack.write_text(PACK.format(first="___", second="___"), encoding="utf-8")
    monkeypatch.setattr(audit, "HUMAN_PACK", pack)
    responses = tmp_path / "responses.jsonl"
    responses.write_text(json.dumps({"id": "p/1/g0", "content": reply("sufficient")}) + "\n", encoding="utf-8")
    with pytest.raises(audit.MissingHumanVerdicts):
        audit.score_pilot(responses, tmp_path)
    assert not (tmp_path / "pilot" / "gate_report.json").exists()


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


def gate_case(human_labels, auditor_labels, strata_names):
    ids = [f"t{index}" for index in range(len(human_labels))]
    human = dict(zip(ids, human_labels, strict=True))
    auditor = {trace: {"label": label} for trace, label in zip(ids, auditor_labels, strict=True) if label is not None}
    return audit.evaluate_gate(human, auditor, dict(zip(ids, strata_names, strict=True)))


S, M, W, X = audit.SUFFICIENT, audit.MENTION_ONLY, audit.WRONG, audit.ABSTAIN


def test_gate_passes_at_ten_of_ten():
    report = gate_case([S] * 10 + [M] * 5, [S] * 10 + [M] * 5, [A] * 10 + [C] * 5)
    assert report["passed"] and report["decision"] == "scale_stratum_a"
    assert report["precision"] == 1.0 and report["recall"] == 1.0 and report["coverage"] == 1.0
    assert report["protocol_sha256"] == audit.protocol_sha256()


def test_gate_precision_boundary():
    nine_of_ten = gate_case([S] * 9 + [M], [S] * 10, [A] * 10)
    assert nine_of_ten["precision"] == 0.9 and nine_of_ten["passed"]
    eight_of_nine = gate_case([S] * 8 + [M], [S] * 9, [A] * 9)
    assert eight_of_nine["precision"] < 0.9 and not eight_of_nine["passed"]
    assert eight_of_nine["decision"] == "retain_shortest_natural"
    assert eight_of_nine["false_accepts"] == ["t8"]


def test_one_stratum_c_false_accept_fails_a_gate_with_high_precision():
    report = gate_case([S] * 19 + [M], [S] * 20, [A] * 19 + [C])
    assert report["precision"] == 0.95 and report["checks"]["precision_at_least_0.90"]
    assert report["stratum_c_false_accepts"] == ["t19"] and not report["passed"]


def test_gate_cannot_pass_by_abstaining():
    few = gate_case([S] * 10, [S] * 4 + [X] * 6, [A] * 10)
    assert few["precision"] == 1.0 and not few["checks"]["accepted_at_least_5"] and not few["passed"]
    low_recall = gate_case([S] * 12, [S] * 5 + [None] * 7, [A] * 12)
    assert low_recall["accepted"] == 5 and low_recall["recall"] < 0.5 and not low_recall["passed"]
    assert low_recall["abstained"] == 7 and low_recall["coverage"] == pytest.approx(5 / 12)
    nothing = gate_case([S] * 6, [X] * 6, [A] * 6)
    assert nothing["precision"] is None and nothing["precision_wilson_95"] is None and not nothing["passed"]


def test_stratum_b_needs_its_own_accepted_cuts():
    base_h, base_a, base_s = [S] * 10, [S] * 10, [A] * 10
    two = gate_case(base_h + [S, S], base_a + [S, S], base_s + [B, B])
    three = gate_case(base_h + [S] * 3, base_a + [S] * 3, base_s + [B] * 3)
    flawed = gate_case([S] * 30 + [S] * 3 + [M], [S] * 34, [A] * 30 + [B] * 4)
    assert two["passed"] and not two["stratum_b_eligible"]
    assert three["passed"] and three["stratum_b_eligible"]
    assert flawed["passed"] and flawed["by_stratum"][B]["false_accepts"] == 1 and not flawed["stratum_b_eligible"]


def test_gate_reports_counts_per_stratum():
    report = gate_case([S, S, M, W, S], [S, X, S, W, S], [A, A, C, C, B])
    assert report["by_stratum"][A] == {"traces": 2, "human_sufficient": 2, "accepted": 1, "false_accepts": 0,
                                       "abstained": 1}  # fmt: skip
    assert report["by_stratum"][C]["false_accepts"] == 1
    assert report["agreement_on_decided"] == pytest.approx(3 / 4)


def test_gate_refuses_a_trace_without_a_stratum():
    with pytest.raises(ValueError, match="not among the candidates"):
        audit.evaluate_gate({"t0": S}, {"t0": accepted()}, {})


def test_wilson_interval():
    low, high = audit.wilson_interval(4, 4)
    assert low == pytest.approx(0.5101, abs=1e-3) and high == pytest.approx(1.0)
    low, high = audit.wilson_interval(9, 10)
    assert low == pytest.approx(0.5958, abs=1e-3) and high == pytest.approx(0.9821, abs=1e-3)
    assert audit.wilson_interval(0, 0) is None


# ---------------------------------------------------------------------------
# Pruning and the matched dataset
# ---------------------------------------------------------------------------


def test_prune_keeps_the_final_answer_and_ends_the_thought_at_the_cut():
    text = f"{PREFIX}derive 4. now doubt it at length.{END}The answer is \\boxed{{4}}"
    cut = text.index(" now doubt")
    assert audit.prune_generated(text, cut, PREFIX, END) == f"{PREFIX}derive 4.{END}The answer is \\boxed{{4}}"


def test_prune_refuses_cuts_outside_the_reasoning():
    text = f"{PREFIX}derive 4.{END}answer"
    close = text.index(END)
    assert audit.prune_generated(text, len(PREFIX), PREFIX, END) is None
    assert audit.prune_generated(text, close, PREFIX, END) is None
    assert audit.prune_generated(text, close + 3, PREFIX, END) is None
    assert audit.prune_generated(text + " ", close - 0, PREFIX, END) is None
    assert audit.prune_generated("no thought here", 4, PREFIX, END) is None
    assert audit.prune_generated(f"{PREFIX}derive 4.   {END}answer", len(PREFIX) + 9, PREFIX, END) is None


def base_row(row_id: str, category: str = "math") -> dict:
    return {"id": row_id, "category": category, "source": "s", "tools": "[]",
            "messages": json.dumps([{"role": "user", "content": row_id}, {"role": "assistant", "content": "a"}])}  # fmt: skip


def pruned_arm(accepted_cuts, texts, base_tokens, renders=lambda prompt, text: True):
    rows = [base_row("sft20a/p1/g0"), base_row("gen/7", "general"), base_row("sft20a/p2/g4")]
    return rows, audit.build_pruned_rows(
        rows, accepted_cuts, texts, base_tokens,
        prune=lambda text, cut: text[:cut] if cut < len(text) else None,
        count_tokens=len,
        renders_back=renders,
        make_row=lambda problem, k, prompt, text: {"id": f"ecn23/{problem}/g{k}", "category": "math", "text": text},
    )  # fmt: skip


def test_pruned_arm_replaces_in_place_with_the_shortest_accepted_cut():
    texts = {"p1/g0": "x" * 50, "p1/g3": "y" * 50, "p9/g0": "z" * 50}
    rows, (pruned, report) = pruned_arm({"p1/g0": 30, "p1/g3": 20, "p9/g0": 5}, texts,
                                        {"sft20a/p1/g0": 40, "sft20a/p2/g4": 25})  # fmt: skip
    assert [row["id"] for row in pruned] == ["ecn23/p1/g3", "gen/7", "sft20a/p2/g4"]
    assert pruned[1] == rows[1] and pruned[2] == rows[2]
    assert report["rows_replaced"] == 1 and report["rows_identical_to_base"] == 2
    assert report["math_completion_tokens"] == {"base": 65, "pruned": 45, "ratio": pytest.approx(45 / 65)}
    assert report["lineage"][0] | {"pruned_text_sha256": ""} == {
        "problem": "p1", "base_row": "sft20a/p1/g0", "pruned_row": "ecn23/p1/g3", "rollout": "p1/g3",
        "cut_char": 20, "base_tokens": 40, "pruned_tokens": 20, "pruned_text_sha256": "",
    }  # fmt: skip


def test_pruned_arm_keeps_the_base_row_when_no_cut_helps():
    texts = {"p1/g0": "x" * 50, "p1/g1": "y" * 50, "p1/g2": "z" * 10}
    _, (pruned, report) = pruned_arm(
        {"p1/g0": 45, "p1/g1": 20, "p1/g2": 99}, texts, {"sft20a/p1/g0": 40, "sft20a/p2/g4": 25},
        renders=lambda prompt, text: not text.startswith("y"),
    )
    assert [row["id"] for row in pruned] == ["sft20a/p1/g0", "gen/7", "sft20a/p2/g4"]
    assert report["rows_replaced"] == 0 and report["math_completion_tokens"]["ratio"] == 1.0
    assert report["accepted_cuts_not_used"] == {"cut_outside_reasoning": 1, "not_shorter": 1,
                                                "does_not_render_back": 1}  # fmt: skip


def test_pruned_arm_must_hold_the_same_problems():
    rows = [base_row("sft20a/p1/g0")]
    with pytest.raises(ValueError, match="row for row"):
        audit.build_pruned_rows(
            rows, {"p1/g0": 5}, {"p1/g0": "x" * 50}, {"sft20a/p1/g0": 40},
            prune=lambda text, cut: text[:cut], count_tokens=len, renders_back=lambda prompt, text: True,
            make_row=lambda problem, k, prompt, text: {"id": "ecn23/other/g0", "category": "math"},
        )  # fmt: skip


# ---------------------------------------------------------------------------
# The job and its cost
# ---------------------------------------------------------------------------


def test_both_auditor_jobs_fit_the_cap_together():
    pilot, scale = (bundles.worst_case_dollars(bundle) for bundle in (audit.PILOT_BUNDLE, audit.SCALE_BUNDLE))
    assert pilot == pytest.approx(30 * 2.75 / 60) and scale == pytest.approx(85 * 2.75 / 60)
    assert bundles.require_within_cap(audit.SCALE_BUNDLE, pilot) <= audit.HF_CAP_DOLLARS
    with pytest.raises(ValueError, match="over the"):
        bundles.require_within_cap(audit.SCALE_BUNDLE, audit.HF_CAP_DOLLARS - scale + 0.01)


def test_job_command_is_a_dry_run_unless_asked_to_submit():
    command = bundles.job_command(audit.PILOT_BUNDLE, "user/bucket")
    assert "--dry-run" in command and "--detach" not in command
    assert command[command.index("--flavor") + 1] == "rtx-pro-6000"
    assert command[command.index("--timeout") + 1] == "30m"
    assert "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0" in command
    assert "ecn_audit_job.py" in command[-1] and "exit $code" in command[-1]
    assert "--detach" in bundles.job_command(audit.PILOT_BUNDLE, "user/bucket", submit=True)


def test_launch_without_submit_runs_no_command(tmp_path):
    requests = tmp_path / "requests.jsonl"
    requests.write_text("{}\n", encoding="utf-8")

    def forbidden(command, **kwargs):
        raise AssertionError(f"a dry run ran {command}")

    record = bundles.launch(audit.PILOT_BUNDLE, "user/bucket", {"requests.jsonl": requests}, run_cli=forbidden)
    assert record["submitted"] is False and record["worst_case_dollars"] == 1.38


def test_staging_guard():
    assert bundles.require_staging_headroom(66_976_867_090, 7_900_000_000) == 74_876_867_090
    with pytest.raises(ValueError, match="guard"):
        bundles.require_staging_headroom(66_976_867_090, 15_900_000_000)


def test_unpriced_flavor_is_refused():
    with pytest.raises(ValueError, match="no listed price"):
        bundles.job_command(dataclasses.replace(audit.PILOT_BUNDLE, flavor="a100x8"), "user/bucket")


def test_run_stops_before_any_job_while_verdicts_are_missing(tmp_path, monkeypatch):
    pack = tmp_path / "pack.md"
    pack.write_text(PACK.format(first="___", second="___"), encoding="utf-8")
    monkeypatch.setattr(audit, "HUMAN_PACK", pack)
    monkeypatch.setattr(audit, "pilot_requests", lambda out=None: tmp_path / "requests.jsonl")
    (tmp_path / "requests.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(bundles, "launch", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("launched")))
    with pytest.raises(audit.MissingHumanVerdicts):
        audit.run("user/bucket", submit=True, out=tmp_path)


# ---------------------------------------------------------------------------
# The fallback auditor, the deadline and the reference counts
# ---------------------------------------------------------------------------


def test_fallback_has_its_own_protocol_and_serve_arguments(monkeypatch):
    primary = job.serve_command(job.AUDITOR_MODEL, job.AUDITOR_REVISION)
    fallback = job.serve_command(job.FALLBACK_MODEL, job.FALLBACK_REVISION)
    assert "--reasoning-parser" not in primary and fallback[-2:] == ["--reasoning-parser", "qwen3"]
    digest = audit.protocol_sha256(job.FALLBACK_MODEL, job.FALLBACK_REVISION)
    assert digest == "6aeb402ea7ba28487818400e8505da2560884c341481bdc9ddb7ee3de7cfa869" != audit.protocol_sha256()
    monkeypatch.setattr(job, "SERVE_ARGUMENTS", {})
    assert audit.protocol_sha256(job.FALLBACK_MODEL, job.FALLBACK_REVISION) != digest


def test_only_the_pilot_has_a_fallback_and_both_jobs_keep_a_publish_margin():
    pilot, scale = audit.PILOT_BUNDLE.shell, audit.SCALE_BUNDLE.shell
    assert f"--fallback-model {job.FALLBACK_MODEL} --fallback-revision {job.FALLBACK_REVISION}" in pilot
    assert "--fallback" not in scale and f"--model {job.AUDITOR_MODEL} --revision {job.AUDITOR_REVISION}" in scale
    assert "--deadline-minutes 25;" in pilot and "--deadline-minutes 80;" in scale
    passed = audit._bundle("scale", 85, job.FALLBACK_MODEL, job.FALLBACK_REVISION).shell
    assert f"--model {job.FALLBACK_MODEL} --revision {job.FALLBACK_REVISION} --deadline" in passed


def test_requests_past_the_deadline_are_failed_records(monkeypatch):
    monkeypatch.setattr(job, "_ask", lambda request: {"id": request["id"], "content": "{}"})
    assert job._collect([{"id": "a"}, {"id": "b"}], None) == [{"id": "a", "content": "{}"}, {"id": "b", "content": "{}"}]

    def slow(request):
        job.time.sleep(0.5)
        return {"id": request["id"], "content": "{}"}

    monkeypatch.setattr(job, "_ask", slow)
    records = job._collect([{"id": "a"}], job.time.monotonic() - 1.0)
    assert records == [{"id": "a", "content": None, "error": "not answered before the job's deadline"}]


def run_job_main(tmp_path, monkeypatch, failing, extra=()):
    calls = []

    def fake(requests_path, out_path, model, revision, log_path, *, ready_timeout, deadline):
        calls.append((model, revision, ready_timeout))
        if model in failing:
            raise RuntimeError(f"{model} cannot be served")
        return {"model": model, "revision": revision}

    monkeypatch.setattr(job, "serve_and_audit", fake)
    out = tmp_path / "responses.jsonl"
    code = job.main(["--requests", str(tmp_path / "r.jsonl"), "--out", str(out), *extra])
    summary = out.with_suffix(".summary.json")
    return code, calls, json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else None


FALLBACK_ARGS = ("--fallback-model", job.FALLBACK_MODEL, "--fallback-revision", job.FALLBACK_REVISION)


def test_job_serves_the_fallback_only_after_a_technical_failure(tmp_path, monkeypatch):
    code, calls, summary = run_job_main(tmp_path, monkeypatch, {job.AUDITOR_MODEL}, FALLBACK_ARGS)
    assert code == 0 and [call[0] for call in calls] == [job.AUDITOR_MODEL, job.FALLBACK_MODEL]
    assert calls[0][2] == job.PRIMARY_READY_SECONDS < job.READY_TIMEOUT_SECONDS == calls[1][2]
    assert summary["model"] == job.FALLBACK_MODEL and summary["primary_failure"]["model"] == job.AUDITOR_MODEL


def test_job_keeps_the_primary_when_it_works_and_fails_without_a_fallback(tmp_path, monkeypatch):
    code, calls, summary = run_job_main(tmp_path, monkeypatch, set(), FALLBACK_ARGS)
    assert code == 0 and len(calls) == 1 and summary["model"] == job.AUDITOR_MODEL and summary["primary_failure"] is None
    code, calls, summary = run_job_main(tmp_path / "x", monkeypatch, {job.AUDITOR_MODEL})
    assert code == 1 and len(calls) == 1 and calls[0][2] == job.READY_TIMEOUT_SECONDS and summary is None
    code, calls, _ = run_job_main(tmp_path / "y", monkeypatch, {job.AUDITOR_MODEL, job.FALLBACK_MODEL}, FALLBACK_ARGS)
    assert code == 1 and len(calls) == 2


def write_responses(tmp_path, model, revision):
    responses = tmp_path / "responses.jsonl"
    responses.write_text(json.dumps({"id": "p/1/g0", "content": reply("sufficient")}) + "\n", encoding="utf-8")
    if model:
        summary = {"model": model, "revision": revision, "primary_failure": None}
        responses.with_suffix(".summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return responses


def test_answering_auditor_is_read_from_the_summary_or_refused(tmp_path):
    with pytest.raises(ValueError, match="answering auditor is unknown"):
        audit.answering_auditor(write_responses(tmp_path, None, None))
    with pytest.raises(ValueError, match="neither frozen auditor"):
        audit.answering_auditor(write_responses(tmp_path, job.FALLBACK_MODEL, job.AUDITOR_REVISION))
    found = audit.answering_auditor(write_responses(tmp_path, job.FALLBACK_MODEL, job.FALLBACK_REVISION))
    assert found["is_fallback"] and found["protocol_sha256"] == audit.protocol_sha256(found["model"], found["revision"])
    found = audit.answering_auditor(write_responses(tmp_path, job.AUDITOR_MODEL, job.AUDITOR_REVISION))
    assert not found["is_fallback"] and found["protocol_sha256"] == audit.protocol_sha256()


def test_confusion_counts_treat_an_abstention_as_no_accept():
    human = {"p": S, "q": S, "r": M, "s": W, "t": M}
    auditor = {"p": accepted(S), "q": accepted(X), "r": accepted(S), "s": accepted(M)}
    counts = audit.confusion_counts(human, auditor)
    assert (counts["true_positives"], counts["false_positives"], counts["false_negatives"], counts["true_negatives"]) == (
        1, 1, 1, 2)  # fmt: skip
    assert counts["abstentions"] == 2 and counts["abstentions_on_reference_positives"] == 1
    assert counts["precision"] == 0.5 and counts["recall"] == 0.5 and counts["coverage"] == pytest.approx(0.6)
    eligible = audit.confusion_counts(human, auditor, exclude=["r"])
    assert eligible["traces"] == 4 and eligible["false_positives"] == 0 and eligible["precision"] == 1.0
    assert eligible["recall"] == counts["recall"]


def test_accepted_cuts_leave_out_quarantined_problems():
    quarantined = audit.QUARANTINED_GOLD_TRACES[0].rsplit("/g", 1)[0] + "/g1"
    verdicts = {"p/1/g0": accepted(S), "p/2/g0": accepted(M), quarantined: accepted(S)}
    requests = {trace: {"cut_char": 7} for trace in verdicts}
    assert audit.accepted_cuts(verdicts, requests) == {"p/1/g0": 7}


_VERDICT = '{"verdict": "sufficient", "answer_derived": true, "error_before_cut": false, "rationale": "r"}'


@pytest.mark.parametrize("header", ["assistantfinal", "assistantfinal JSON", "assistantfinal json"])
def test_final_channel_text_isolates_the_final_message_of_a_leaked_harmony_reply(header):
    leaked = f'analysisThe verdict could be {{"verdict": "wrong"}} or not.{header}{_VERDICT}'
    assert audit.parse_auditor_verdict(leaked)["label"] == audit.ABSTAIN
    assert audit.final_channel_text(leaked) == _VERDICT
    assert audit.parse_auditor_verdict(audit.final_channel_text(leaked))["label"] == audit.SUFFICIENT


@pytest.mark.parametrize("content", [None, "", _VERDICT, "analysis, no final channel", "x assistantfinal" + _VERDICT])
def test_final_channel_text_leaves_every_other_reply_unchanged(content):
    assert audit.final_channel_text(content) == content


def test_final_channel_text_keeps_the_strict_parser_for_a_malformed_final_message():
    for final in ("Verdict: sufficient", _VERDICT + " trailing words", "json " + _VERDICT[:-1]):
        text = audit.final_channel_text("analysisthinking" + "assistantfinal" + final)
        assert audit.parse_auditor_verdict(text)["label"] == audit.ABSTAIN


def test_read_auditor_responses_reads_the_final_channel(tmp_path):
    path = tmp_path / "responses.jsonl"
    rows = [
        {"id": "a", "content": "analysisthinkingassistantfinal JSON" + _VERDICT, "finish_reason": "stop"},
        {"id": "b", "content": "analysisthinkingassistantfinal" + _VERDICT, "finish_reason": "length"},
        {"id": "c", "content": "analysisthinking", "finish_reason": "stop"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    parsed = audit.read_auditor_responses(path)
    assert [parsed[key]["label"] for key in "abc"] == [audit.SUFFICIENT, audit.ABSTAIN, audit.ABSTAIN]
