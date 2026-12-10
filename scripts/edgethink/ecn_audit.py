"""Open-weights audit of early-correct-answer (ECN) cuts: the 30-trace validation gate, Stratum A scaling and the
matched pruned dataset.

    python scripts/edgethink/ecn_audit.py status                       # are the 30 human verdicts filled?
    python scripts/edgethink/ecn_audit.py run --bucket <user>/<bucket> # dry run of the whole pipeline
    python scripts/edgethink/ecn_audit.py run --bucket <user>/<bucket> --submit

The auditor is an open-weights model served by the unmodified vLLM image on one ``rtx-pro-6000`` job
(``ecn_audit_job.py``). It reads the problem, the gold answer and the trace up to a candidate cut, and answers in
JSON by prompt alone; a reply that does not parse, or contradicts itself, is an abstention. The prompt, the sampling
and the gate below are fixed here before any human verdict is read. A human fills ``logs/20a/ecn_manual_audit_30.md``;
nothing in this module writes a verdict into it. The pilot serves the fallback auditor when the primary fails
technically; the gate and every later stage then name the auditor that answered, under its own protocol digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import ecn_audit_job as job  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402

LOGS = REPO_ROOT / "logs" / "20a"
HUMAN_PACK = LOGS / "ecn_manual_audit_30.md"
CANDIDATES = LOGS / "ecn_candidates_150.jsonl"
OUT_DIR = REPO_ROOT / "artifacts" / "ecn_audit_23"
BASE_ARM = "shortest_natural_sft"
PRUNED_ARM = "ecn_pruned_sft"
REMOTE_ROOT = "ecn_audit_23"

SUFFICIENT, MENTION_ONLY, WRONG, ABSTAIN = "sufficient", "mention_only", "wrong", "abstain"
LABELS = (SUFFICIENT, MENTION_ONLY, WRONG)
HUMAN_LABELS = {"sufficient derivation": SUFFICIENT, "mention only": MENTION_ONLY, "wrong": WRONG}
STRATUM_A = "a_long_correct_early_or_hesitant"
STRATUM_B = "b_failed_early_mention_then_reconsidered"
STRATUM_C = "c_incorrect_numeric_gold_match"

# The validation gate. An accepted cut is one the auditor calls ``sufficient``.
MIN_PRECISION = 0.90
MAX_STRATUM_C_FALSE_ACCEPTS = 0
# Against a pass by abstention: with fewer than 5 accepted cuts a 90% observed precision says little (the 95%
# Wilson lower bound of 4 of 4 is 0.51), and an auditor that finds under half of the cuts the human accepted
# would prune too little of Stratum A to change the training data.
MIN_ACCEPTED = 5
MIN_RECALL = 0.50
MIN_STRATUM_B_ACCEPTED = 3

HF_CAP_DOLLARS = 5.50
PILOT_TIMEOUT_MINUTES = 30
SCALE_TIMEOUT_MINUTES = 85
# Minutes of a job's limit kept for stopping the server and publishing what was answered.
PUBLISH_MARGIN_MINUTES = 5
# The reference cases whose dataset gold answer is wrong (``quarantined_labels.json``). They stay in the gate as
# negatives; the eligible-set counts beside the gate leave them out.
QUARANTINED_GOLD_TRACES = ("train_math/25626/g5", "train_math_v4/27241/g6", "train_math_v4/24250/g3")
FLAVOR = "rtx-pro-6000"

SYSTEM_PROMPT = (
    "You audit a student's reasoning on a math problem. You are given the problem, the known correct final answer "
    "and the student's reasoning UP TO A CUT. Decide whether the reasoning before the cut already contains a "
    "complete and correct derivation of the correct answer, so that the student could have stopped there.\n"
    "- sufficient: every step needed to reach the answer is present before the cut, the steps are valid, and the "
    "answer they reach is the correct one.\n"
    "- mention_only: the correct answer appears before the cut, but as a guess, a candidate, an intermediate "
    "value, a restatement or a coincidence, or the derivation of it is incomplete.\n"
    "- wrong: the reasoning before the cut contains an error that the answer depends on, or the value at the cut "
    "is not the correct answer to the problem.\n"
    "Check the derivation yourself; do not trust the student's claims. When unsure between sufficient and "
    "anything else, do not answer sufficient.\n"
    "Reply with one JSON object and nothing else, with exactly these keys: "
    '{"verdict": "sufficient" | "mention_only" | "wrong", "answer_derived": true | false, '
    '"error_before_cut": true | false, "rationale": "<at most two sentences>"}'
)
USER_TEMPLATE = (
    "PROBLEM:\n{problem}\n\nCORRECT FINAL ANSWER: {gold}\n\nSTUDENT REASONING UP TO THE CUT:\n{prefix}\n\n[CUT]"
)
VERDICT_KEYS = ("verdict", "answer_derived", "error_before_cut", "rationale")
_HEADER = re.compile(r"^### [a-e]\d+\. `(?P<id>[^`]+)`\s*$")
_VERDICT_LINE = re.compile(r"^Reviewer verdict:\s*(?P<text>.*)$")
_VERDICT_OPTIONS = "(sufficient derivation / mention only / wrong)"
_FENCE = re.compile(r"^```(?:json)?\s*\n(?P<body>.*)\n```$", re.DOTALL)
# A harmony reply served without a reasoning parser, its special tokens stripped: the analysis channel, then the
# final channel's header (with an optional ``json`` content type) and message.
_LEAKED_ANALYSIS = "analysis"
_FINAL_HEADER = "assistantfinal"
_FINAL_CONTENT_TYPE = re.compile(r"^\s*json\s*(?=\{)", re.IGNORECASE)


class MissingHumanVerdicts(RuntimeError):
    """The review pack still holds entries without one of the three verdicts."""

    def __init__(self, missing: Sequence[str]):
        self.missing = list(missing)
        super().__init__(
            f"{len(self.missing)} of the review pack's traces have no human verdict (first: {self.missing[:3]}): "
            f"a person fills {HUMAN_PACK.name}; no auditor run starts before that"
        )


def protocol_sha256(model: Optional[str] = None, revision: Optional[str] = None) -> str:
    """One digest over everything the gate freezes: the auditor (the primary unless one is named), its sampling
    and serve arguments, the prompt and the thresholds."""
    model = model or job.AUDITOR_MODEL
    frozen = {
        "model": model, "revision": revision or job.AUDITOR_REVISION, "sampling": job.SAMPLING,
        "max_model_len": job.MAX_MODEL_LEN, "system": SYSTEM_PROMPT, "user": USER_TEMPLATE,
        "gate": [MIN_PRECISION, MAX_STRATUM_C_FALSE_ACCEPTS, MIN_ACCEPTED, MIN_RECALL, MIN_STRATUM_B_ACCEPTED],
    }  # fmt: skip
    if job.SERVE_ARGUMENTS.get(model):
        frozen["serve_arguments"] = list(job.SERVE_ARGUMENTS[model])
    return hashlib.sha256(json.dumps(frozen, sort_keys=True).encode("utf-8")).hexdigest()


def auditor_messages(problem: str, gold: str, prefix: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(problem=problem.strip(), gold=gold.strip(), prefix=prefix)},
    ]


def final_channel_text(content: Optional[str]) -> Optional[str]:
    """The final-channel message of a reply whose analysis channel leaked into its content; any other reply
    unchanged. Reads the reply's framing only, never a verdict."""
    if not isinstance(content, str) or not content.startswith(_LEAKED_ANALYSIS) or _FINAL_HEADER not in content:
        return content
    return _FINAL_CONTENT_TYPE.sub("", content.rsplit(_FINAL_HEADER, 1)[1])


def parse_auditor_verdict(content: Optional[str]) -> dict[str, Any]:
    """The auditor's verdict, or an abstention with its reason. Never raises.

    Accepted: one JSON object, bare or in one code fence, with exactly ``VERDICT_KEYS``, a verdict of ``LABELS``
    and two booleans. A ``sufficient`` that says the answer was not derived, or that an error precedes the cut,
    contradicts itself and is an abstention.
    """

    def abstain(reason: str) -> dict[str, Any]:
        return {"label": ABSTAIN, "abstain_reason": reason}

    if not isinstance(content, str) or not content.strip():
        return abstain("empty reply")
    text = content.strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group("body").strip()
    try:
        reply = json.loads(text)
    except ValueError:
        return abstain("not one JSON object")
    if not isinstance(reply, dict) or sorted(reply) != sorted(VERDICT_KEYS):
        return abstain("wrong keys")
    if reply["verdict"] not in LABELS:
        return abstain("unknown verdict")
    if not isinstance(reply["answer_derived"], bool) or not isinstance(reply["error_before_cut"], bool):
        return abstain("a flag is not a boolean")
    if reply["verdict"] == SUFFICIENT and (not reply["answer_derived"] or reply["error_before_cut"]):
        return abstain("sufficient contradicts its own flags")
    return {"label": reply["verdict"], "rationale": str(reply["rationale"])[:500]}


def parse_human_verdicts(markdown: str) -> dict[str, str]:
    """Trace id to the human's label, read from the review pack.

    Raises :class:`MissingHumanVerdicts` when an entry is blank or holds another text than one of the three
    verdicts, and ``ValueError`` when a verdict line has no trace above it.
    """
    verdicts: dict[str, str] = {}
    missing: list[str] = []
    current: Optional[str] = None
    for line in markdown.splitlines():
        header = _HEADER.match(line)
        if header:
            current = header.group("id")
            continue
        verdict = _VERDICT_LINE.match(line)
        if not verdict:
            continue
        if current is None:
            raise ValueError("a reviewer verdict line stands above the first trace")
        written = verdict.group("text").replace(_VERDICT_OPTIONS, "").strip().strip("_*`. ").lower()
        if written in HUMAN_LABELS:
            verdicts[current] = HUMAN_LABELS[written]
        else:
            missing.append(current)
        current = None
    if missing:
        raise MissingHumanVerdicts(missing)
    return verdicts


def wilson_interval(successes: int, total: int, z: float = 1.959964) -> Optional[tuple[float, float]]:
    """The Wilson score interval of ``successes`` of ``total``; ``None`` for an empty sample."""
    if total == 0:
        return None
    share = successes / total
    spread = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    centre, scale = share + z * z / (2 * total), 1 + z * z / total
    return (max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale))


def evaluate_gate(
    human: Mapping[str, str], auditor: Mapping[str, Mapping[str, Any]], strata: Mapping[str, str]
) -> dict[str, Any]:
    """The validation gate over the traces the human judged.

    ``auditor`` maps a trace id to :func:`parse_auditor_verdict`'s result; a trace it does not hold (no cut, or a
    request that failed) is an abstention. Raises ``ValueError`` when a judged trace has no stratum.
    """
    unknown = sorted(set(human) - set(strata))
    if unknown:
        raise ValueError(f"{len(unknown)} judged traces are not among the candidates, e.g. {unknown[:3]}")
    labels = {trace: (auditor.get(trace) or {"label": ABSTAIN})["label"] for trace in human}
    accepted = sorted(trace for trace, label in labels.items() if label == SUFFICIENT)
    true_accepts = [trace for trace in accepted if human[trace] == SUFFICIENT]
    false_accepts = [trace for trace in accepted if human[trace] != SUFFICIENT]
    human_sufficient = [trace for trace, label in human.items() if label == SUFFICIENT]
    abstained = [trace for trace, label in labels.items() if label == ABSTAIN]
    stratum_c_false = [trace for trace in false_accepts if strata[trace] == STRATUM_C]
    precision = len(true_accepts) / len(accepted) if accepted else None
    recall = len(true_accepts) / len(human_sufficient) if human_sufficient else None
    checks = {
        "precision_at_least_0.90": precision is not None and precision >= MIN_PRECISION,
        "no_false_accept_in_stratum_c": len(stratum_c_false) <= MAX_STRATUM_C_FALSE_ACCEPTS,
        "accepted_at_least_5": len(accepted) >= MIN_ACCEPTED,
        "recall_at_least_0.50": recall is not None and recall >= MIN_RECALL,
    }
    by_stratum = {}
    for stratum in sorted({strata[trace] for trace in human}):
        members = [trace for trace in human if strata[trace] == stratum]
        taken = [trace for trace in members if labels[trace] == SUFFICIENT]
        by_stratum[stratum] = {
            "traces": len(members),
            "human_sufficient": sum(human[trace] == SUFFICIENT for trace in members),
            "accepted": len(taken),
            "false_accepts": sum(human[trace] != SUFFICIENT for trace in taken),
            "abstained": sum(labels[trace] == ABSTAIN for trace in members),
        }
    passed = all(checks.values())
    stratum_b = by_stratum.get(STRATUM_B, {"accepted": 0, "false_accepts": 0})
    return {
        "protocol_sha256": protocol_sha256(),
        "traces": len(human),
        "accepted": len(accepted),
        "true_accepts": len(true_accepts),
        "false_accepts": false_accepts,
        "stratum_c_false_accepts": stratum_c_false,
        "abstained": len(abstained),
        "coverage": 1 - len(abstained) / len(human) if human else None,
        "precision": precision,
        "precision_wilson_95": wilson_interval(len(true_accepts), len(accepted)),
        "recall": recall,
        "recall_wilson_95": wilson_interval(len(true_accepts), len(human_sufficient)),
        "agreement_on_decided": (
            sum(labels[trace] == human[trace] for trace in human if labels[trace] != ABSTAIN)
            / max(1, len(human) - len(abstained))
        ),
        "by_stratum": by_stratum,
        "checks": checks,
        "passed": passed,
        "decision": "scale_stratum_a" if passed else "retain_shortest_natural",
        "stratum_b_eligible": (
            passed and stratum_b["accepted"] >= MIN_STRATUM_B_ACCEPTED and stratum_b["false_accepts"] == 0
        ),
    }


def confusion_counts(
    human: Mapping[str, str], auditor: Mapping[str, Mapping[str, Any]], exclude: Sequence[str] = ()
) -> dict[str, Any]:
    """Accepted-cut confusion counts over the judged traces outside ``exclude``. An abstention accepts nothing,
    so it is a true negative on a reference negative and a false negative on a reference positive."""
    traces = [trace for trace in human if trace not in set(exclude)]
    labels = {trace: (auditor.get(trace) or {"label": ABSTAIN})["label"] for trace in traces}
    positive = [trace for trace in traces if human[trace] == SUFFICIENT]
    accepted = [trace for trace in traces if labels[trace] == SUFFICIENT]
    true_positives = sum(human[trace] == SUFFICIENT for trace in accepted)
    abstained = sum(label == ABSTAIN for label in labels.values())
    return {
        "traces": len(traces),
        "reference_positives": len(positive),
        "reference_negatives": len(traces) - len(positive),
        "true_positives": true_positives,
        "false_positives": len(accepted) - true_positives,
        "false_negatives": len(positive) - true_positives,
        "true_negatives": len(traces) - len(positive) - (len(accepted) - true_positives),
        "abstentions": abstained,
        "abstentions_on_reference_positives": sum(labels[trace] == ABSTAIN for trace in positive),
        "precision": true_positives / len(accepted) if accepted else None,
        "precision_wilson_95": wilson_interval(true_positives, len(accepted)),
        "recall": true_positives / len(positive) if positive else None,
        "recall_wilson_95": wilson_interval(true_positives, len(positive)),
        "coverage": 1 - abstained / len(traces) if traces else None,
    }


def audit_requests(
    candidates: Sequence[Mapping[str, Any]], texts: Mapping[str, str], problems: Mapping[str, str]
) -> list[dict[str, Any]]:
    """One request per candidate that has a cut; a candidate without one is never sent, so never accepted."""
    requests = []
    for candidate in candidates:
        cut = candidate["candidate_cut_char"]
        if cut is None:
            continue
        trace = candidate["id"]
        requests.append({
            "id": trace, "stratum": candidate["stratum"], "cut_char": int(cut),
            "messages": auditor_messages(problems[trace], str(candidate["gold"]), texts[trace][:cut]),
        })  # fmt: skip
    return requests


def read_auditor_responses(path: Path) -> dict[str, dict[str, Any]]:
    """Trace id to parsed verdict; a truncated reply (``finish_reason`` ``length``) is an abstention."""
    parsed = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("finish_reason") == "length":
            parsed[record["id"]] = {"label": ABSTAIN, "abstain_reason": "reply cut at the token limit"}
        else:
            parsed[record["id"]] = parse_auditor_verdict(final_channel_text(record.get("content")))
    return parsed


def accepted_cuts(
    verdicts: Mapping[str, Mapping[str, Any]], requests: Mapping[str, Mapping[str, Any]]
) -> dict[str, int]:
    """Rollout id to cut for every ``sufficient`` verdict, without the problems whose gold answer is quarantined."""
    quarantined = {trace.rsplit("/g", 1)[0] for trace in QUARANTINED_GOLD_TRACES}
    return {trace: int(requests[trace]["cut_char"]) for trace, verdict in verdicts.items()
            if verdict["label"] == SUFFICIENT and trace.rsplit("/g", 1)[0] not in quarantined}  # fmt: skip


def prune_generated(text: str, cut: int, thought_prefix: str, channel_end: str) -> Optional[str]:
    """``text`` with its reasoning ended at ``cut`` and its own final answer kept; ``None`` when the cut does not
    fall inside the reasoning, or would remove nothing."""
    if not text.startswith(thought_prefix) or channel_end not in text:
        return None
    close = text.index(channel_end)
    if not len(thought_prefix) < cut < close or not text[cut:close].strip():
        return None
    return text[:cut] + text[close:]


def build_pruned_rows(
    base_rows: Sequence[Mapping[str, Any]],
    accepted: Mapping[str, int],
    texts: Mapping[str, str],
    base_tokens: Mapping[str, int],
    *,
    prune: Callable[[str, int], Optional[str]],
    count_tokens: Callable[[str], int],
    renders_back: Callable[[Sequence[Mapping[str, Any]], str], bool],
    make_row: Callable[[str, int, Sequence[Mapping[str, Any]], str], dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The pruned arm: ``base_rows`` in their order, a math row replaced where an accepted cut of the same problem
    gives a shorter trace that renders back to its text.

    ``accepted`` maps a rollout id (``<group>/g<k>``) to its accepted cut, ``base_tokens`` a base row id to its
    completion tokens. Every other row, and the order, is the base arm's. Returns the rows and the lineage audit.
    Raises ``ValueError`` when the two arms would hold different problems or row counts.
    """
    by_problem: dict[str, list[str]] = {}
    for rollout in accepted:
        by_problem.setdefault(rollout.rsplit("/g", 1)[0], []).append(rollout)
    rows, lineage, skipped = [], [], {"cut_outside_reasoning": 0, "not_shorter": 0, "does_not_render_back": 0}
    before = after = 0
    for row in base_rows:
        if row["category"] != "math":
            rows.append(dict(row))
            continue
        problem = row["id"].split("/", 1)[1].rsplit("/g", 1)[0]
        tokens = int(base_tokens[row["id"]])
        before += tokens
        prompt = json.loads(row["messages"])[:-1]
        best: Optional[tuple[int, str, str]] = None
        for rollout in sorted(by_problem.get(problem, ())):
            pruned = prune(texts[rollout], accepted[rollout])
            if pruned is None:
                skipped["cut_outside_reasoning"] += 1
            elif not renders_back(prompt, pruned):
                skipped["does_not_render_back"] += 1
            elif (count := count_tokens(pruned)) >= tokens:
                skipped["not_shorter"] += 1
            elif best is None or count < best[0]:
                best = (count, rollout, pruned)
        if best is None:
            rows.append(dict(row))
            after += tokens
            continue
        count, rollout, pruned = best
        replacement = make_row(problem, int(rollout.rsplit("/g", 1)[1]), prompt, pruned)
        rows.append(replacement)
        after += count
        lineage.append({
            "problem": problem, "base_row": row["id"], "pruned_row": replacement["id"], "rollout": rollout,
            "cut_char": accepted[rollout], "base_tokens": tokens, "pruned_tokens": count,
            "pruned_text_sha256": hashlib.sha256(pruned.encode("utf-8")).hexdigest(),
        })  # fmt: skip
    problems = [sorted(r["id"].split("/", 1)[1].rsplit("/g", 1)[0] for r in arm if r["category"] == "math")
                for arm in (base_rows, rows)]  # fmt: skip
    if len(rows) != len(base_rows) or problems[0] != problems[1]:
        raise ValueError("the pruned arm does not hold the base arm's problems row for row")
    audit = {
        "rows": len(rows),
        "math_rows": len(problems[0]),
        "rows_replaced": len(lineage),
        "rows_identical_to_base": sum(new == dict(old) for new, old in zip(rows, base_rows, strict=True)),
        "same_order_as_base": True,
        "accepted_cuts_offered": len(accepted),
        "accepted_cuts_not_used": skipped,
        "math_completion_tokens": {"base": before, "pruned": after, "ratio": after / before if before else None},
        "token_weighting": "the arms share every general row, so pruning lowers the math share of the supervised "
        "tokens by the ratio above; the comparison is per step at equal rows, not at equal math tokens",
        "lineage": lineage,
    }
    return rows, audit


# ---------------------------------------------------------------------------
# Workstation stages
# ---------------------------------------------------------------------------


def human_status() -> dict[str, Any]:
    """Whether the review pack is filled, without raising."""
    try:
        verdicts = parse_human_verdicts(HUMAN_PACK.read_text(encoding="utf-8"))
    except MissingHumanVerdicts as error:
        return {"filled": False, "missing": len(error.missing), "first_missing": error.missing[:5]}
    counts = {label: sum(value == label for value in verdicts.values()) for label in LABELS}
    return {"filled": True, "traces": len(verdicts), "counts": counts}


def _bundle(
    stage: str,
    timeout_minutes: int,
    model: str = job.AUDITOR_MODEL,
    revision: str = job.AUDITOR_REVISION,
    fallback: Optional[tuple[str, str]] = None,
) -> bundles.Bundle:
    """The job of one stage: ``model`` answers, and ``fallback`` (model, revision) stands behind it if given."""
    remote = f"{REMOTE_ROOT}/{stage}"
    out = f"/tmp/ecn_audit/{stage}"
    behind = f" --fallback-model {fallback[0]} --fallback-revision {fallback[1]}" if fallback else ""
    shell = (
        f"python3 -u scripts/edgethink/ecn_audit_job.py --requests {bundles.IO_DIR}/requests.jsonl "
        f"--out {out}/responses.jsonl --model {model} --revision {revision}{behind} "
        f"--deadline-minutes {timeout_minutes - PUBLISH_MARGIN_MINUTES}; code=$?; "
        f"mkdir -p {jobs.OUTPUT_MOUNT}/{remote} && cp {out}/* {jobs.OUTPUT_MOUNT}/{remote}/; exit $code"
    )
    return bundles.Bundle(
        name=f"edgethink-ecn-audit-{stage}", flavor=FLAVOR, image=jobs.VLLM_IMAGE, timeout_minutes=timeout_minutes,
        remote=remote, shell=shell, cap_dollars=HF_CAP_DOLLARS,
    )  # fmt: skip


PILOT_BUNDLE = _bundle("pilot", PILOT_TIMEOUT_MINUTES, fallback=(job.FALLBACK_MODEL, job.FALLBACK_REVISION))
SCALE_BUNDLE = _bundle("scale", SCALE_TIMEOUT_MINUTES)
RESULT_FILES = ("responses.jsonl", "responses.summary.json")
_LICENSES = {job.AUDITOR_MODEL: job.AUDITOR_LICENSE, job.FALLBACK_MODEL: job.FALLBACK_LICENSE}


def answering_auditor(responses: Path) -> dict[str, Any]:
    """The auditor that wrote ``responses``, from the job's summary beside it, with its protocol digest.

    Raises ``ValueError`` when the summary is missing or names a model that is neither auditor.
    """
    summary_path = responses.with_suffix(".summary.json")
    if not summary_path.is_file():
        raise ValueError(f"{summary_path.name} is not beside {responses.name}: the answering auditor is unknown")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    known = {job.AUDITOR_MODEL: job.AUDITOR_REVISION, job.FALLBACK_MODEL: job.FALLBACK_REVISION}
    model, revision = summary["model"], summary["revision"]
    if known.get(model) != revision:
        raise ValueError(f"the responses name {model}@{revision}, which is neither frozen auditor")
    return {
        "model": model, "revision": revision, "license": _LICENSES[model],
        "is_fallback": model != job.AUDITOR_MODEL, "primary_failure": summary.get("primary_failure"),
        "protocol_sha256": protocol_sha256(model, revision),
    }  # fmt: skip


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _rollout_key(trace: str) -> tuple[str, int]:
    group, k = trace.rsplit("/g", 1)
    return group, int(k)


def pilot_requests(out: Path = OUT_DIR) -> Path:
    """The requests of the review pack's traces: the first ``REVIEW_PER_STRATUM`` candidates of each stratum."""
    import ecn_pilot  # noqa: PLC0415 - needs the datasets package, which the vLLM image may not hold
    import sft_efficiency_data as data  # noqa: PLC0415

    candidates = list(data.iter_jsonl(CANDIDATES))
    reviewed = [c for stratum in ecn_pilot.STRATA
                for c in [x for x in candidates if x["stratum"] == stratum][: ecn_pilot.REVIEW_PER_STRATUM]]  # fmt: skip
    groups = data.ROLLOUTS / "groups.jsonl"
    texts = data.read_texts(groups, {_rollout_key(c["id"]) for c in reviewed})
    wanted = {_rollout_key(c["id"])[0] for c in reviewed}
    problems = {r["id"]: str(r["messages"][-1]["content"]) for r in data.iter_jsonl(groups) if r["id"] in wanted}
    requests = audit_requests(
        reviewed,
        {c["id"]: texts[_rollout_key(c["id"])] for c in reviewed},
        {c["id"]: problems[_rollout_key(c["id"])[0]] for c in reviewed},
    )
    return _write_jsonl(out / "pilot" / "requests.jsonl", requests)


def scale_requests(out: Path = OUT_DIR, strata: Sequence[str] = (STRATUM_A,)) -> Path:
    """The requests of every rollout of ``strata`` that has a cut, from the full screening."""
    import ecn_pilot  # noqa: PLC0415
    import sft_efficiency_data as data  # noqa: PLC0415

    groups, grades = data.ROLLOUTS / "groups.jsonl", data.ROLLOUTS / "grades.jsonl"
    rollouts = data.load_rollouts(grades)
    meta = data.scan_texts(groups, rollouts)
    members = []
    for group, rows in rollouts.items():
        usable = sum(r["usable"] for r in rows)
        for r in rows:
            found = [s for s in ecn_pilot.strata_of(r, usable, meta[group]["answer"]) if s in strata]
            if found:
                members.append((group, r, found[0]))
    texts = data.read_texts(groups, {(group, r["k"]) for group, r, _ in members})
    candidates, by_id, problems = [], {}, {}
    for group, r, stratum in members:
        trace, text = f"{group}/g{r['k']}", texts[(group, r["k"])]
        candidates.append({"id": trace, "stratum": stratum, "gold": meta[group]["answer"],
                           "candidate_cut_char": ecn_pilot.candidate_cut(text, r["first_mention_end"])})  # fmt: skip
        by_id[trace], problems[trace] = text, str(meta[group]["messages"][-1]["content"])
    return _write_jsonl(out / "scale" / "requests.jsonl", audit_requests(candidates, by_id, problems))


def score_pilot(responses: Path, out: Path = OUT_DIR) -> dict[str, Any]:
    """The gate over the human's verdicts. Raises :class:`MissingHumanVerdicts` while the pack is not filled."""
    human = parse_human_verdicts(HUMAN_PACK.read_text(encoding="utf-8"))
    strata = {json.loads(line)["id"]: json.loads(line)["stratum"]
              for line in CANDIDATES.read_text(encoding="utf-8").splitlines() if line.strip()}  # fmt: skip
    auditor, verdicts = answering_auditor(responses), read_auditor_responses(responses)
    report = evaluate_gate(human, verdicts, strata)
    report |= {
        "protocol_sha256": auditor["protocol_sha256"],
        "auditor": auditor,
        "all_30": confusion_counts(human, verdicts),
        "eligible_without_quarantined_gold": confusion_counts(human, verdicts, QUARANTINED_GOLD_TRACES),
        "labels": {trace: {"reference": human[trace], "auditor": (verdicts.get(trace) or {"label": ABSTAIN})["label"]}
                   for trace in sorted(human)},  # fmt: skip
    }
    (out / "pilot").mkdir(parents=True, exist_ok=True)
    (out / "pilot" / "gate_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_datasets(responses: Path, out: Path = OUT_DIR) -> dict[str, Any]:
    """Write the pruned arm beside the stored base arm and return the provenance audit."""
    import correct_math_mix  # noqa: PLC0415
    import datasets  # noqa: PLC0415
    import finalize_training_mix as training_mix  # noqa: PLC0415
    import sft_efficiency_data as data  # noqa: PLC0415

    from evaluation.gemma4_tokenizer import (  # noqa: PLC0415
        CHANNEL_END,
        THOUGHT_PREFIX,
        assistant_message_from_generated,
        generated_roundtrips,
        load_gemma4_tokenizer,
    )

    base_dir = data.ARTIFACTS / "sft_efficiency_20a" / BASE_ARM / "dataset"
    stored = datasets.load_from_disk(str(base_dir))
    base_rows, test_rows = list(stored["train"]), list(stored["test"])
    requests = {json.loads(line)["id"]: json.loads(line)
                for line in (responses.parent / "requests.jsonl").read_text(encoding="utf-8").splitlines()}  # fmt: skip
    auditor, verdicts = answering_auditor(responses), read_auditor_responses(responses)
    accepted = accepted_cuts(verdicts, requests)
    groups = data.ROLLOUTS / "groups.jsonl"
    rollouts = data.load_rollouts(data.ROLLOUTS / "grades.jsonl")
    texts = data.read_texts(groups, {_rollout_key(trace) for trace in accepted})
    base_tokens = {row["id"]: rollouts[group][k]["num_tokens"]
                   for row in base_rows if row["category"] == "math"
                   for group, k in [data.row_rollout(row["id"])]}  # fmt: skip
    tokenizer, template = load_gemma4_tokenizer(), training_mix.train_template_text()
    rows, audit = build_pruned_rows(
        base_rows, accepted, {trace: texts[_rollout_key(trace)] for trace in accepted}, base_tokens,
        prune=lambda text, cut: prune_generated(text, cut, THOUGHT_PREFIX, CHANNEL_END),
        count_tokens=lambda text: len(tokenizer.encode(text, add_special_tokens=False)),
        renders_back=lambda prompt, text: generated_roundtrips(
            tokenizer, prompt, text, thinking=True, train_template=template
        ),
        make_row=lambda group, k, prompt, text: {
            "id": f"ecn23/{group}/g{k}", "category": "math",
            "source": data.MATH_SOURCE.format("ECN-pruned at an auditor-accepted cut"),
            "messages": json.dumps([*prompt, assistant_message_from_generated(text)], ensure_ascii=False),
            "tools": None,
        },
    )  # fmt: skip
    data.overlap_checks([row for row in rows if row["category"] == "math"], test_rows)
    saved = correct_math_mix.save_dataset(rows, test_rows, out / PRUNED_ARM / "dataset")
    manifest = {
        "protocol_sha256": auditor["protocol_sha256"],
        "auditor": auditor,
        "base_arm": {"name": BASE_ARM, "dataset": str(base_dir), "rows": len(base_rows)},
        "pruned_arm": {"name": PRUNED_ARM, "dataset": saved},
        "auditor_verdicts": {label: sum(v["label"] == label for v in verdicts.values()) for label in (*LABELS, ABSTAIN)},
        **audit,
    }
    (out / "ecn_datasets_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def run(bucket: str, *, submit: bool, spent_dollars: float = 0.0, out: Path = OUT_DIR) -> dict[str, Any]:
    """The whole pipeline in order, stopping at the first gate that does not pass.

    A dry run (``submit`` false) needs no human verdict and prints both jobs. Raises
    :class:`MissingHumanVerdicts` before anything is uploaded when ``submit`` is set and the pack is not filled.
    """
    status = human_status()
    report: dict[str, Any] = {"protocol_sha256": protocol_sha256(), "human_verdicts": status}
    if submit and not status["filled"]:
        raise MissingHumanVerdicts(status["first_missing"] + ["..."] * max(0, status["missing"] - 5))
    pilot_file = pilot_requests(out)
    pilot = bundles.launch(
        PILOT_BUNDLE, bucket, {"requests.jsonl": pilot_file}, submit=submit, wait=submit,
        spent_dollars=spent_dollars, results=RESULT_FILES, out_dir=out / "pilot",
    )  # fmt: skip
    report["pilot_job"] = pilot
    if not submit:
        report["scale_job"] = bundles.describe(SCALE_BUNDLE, bucket, {"requests.jsonl": out / "scale" / "requests.jsonl"})
        return report
    if pilot.get("stage") != "COMPLETED" or not pilot["files"].get("responses.jsonl"):
        report["stopped"] = "the pilot job did not complete"
        return report
    report["gate"] = score_pilot(out / "pilot" / "responses.jsonl", out)
    if not report["gate"]["passed"]:
        report["stopped"] = "the gate did not pass: the reasoning recipe stays shortest_natural_sft"
        return report
    spent = spent_dollars + float((pilot.get("cost") or {}).get("dollars") or bundles.worst_case_dollars(PILOT_BUNDLE))
    scale_file = scale_requests(out)
    passed = report["gate"]["auditor"]
    scale = bundles.launch(
        _bundle("scale", SCALE_TIMEOUT_MINUTES, passed["model"], passed["revision"]), bucket, {"requests.jsonl": scale_file}, submit=True, wait=True, spent_dollars=spent,
        results=RESULT_FILES, out_dir=out / "scale",
    )  # fmt: skip
    report["scale_job"] = scale
    if scale.get("stage") != "COMPLETED" or not scale["files"].get("responses.jsonl"):
        report["stopped"] = "the scaled job did not complete"
        return report
    report["datasets"] = {k: v for k, v in build_datasets(out / "scale" / "responses.jsonl", out).items() if k != "lineage"}
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="say whether the human review pack is filled")
    running = commands.add_parser("run", help="pilot job, gate, Stratum A job and the matched datasets")
    running.add_argument("--bucket", required=True)
    running.add_argument("--submit", action="store_true", help="default: a dry run that uploads and submits nothing")
    running.add_argument("--spent-dollars", type=float, default=0.0, help="HF dollars this workstream already spent")
    scoring = commands.add_parser("score-pilot", help="the gate over downloaded pilot responses")
    scoring.add_argument("--responses", type=Path, default=OUT_DIR / "pilot" / "responses.jsonl")
    building = commands.add_parser("build-datasets", help="the pruned arm from downloaded scaled responses")
    building.add_argument("--responses", type=Path, default=OUT_DIR / "scale" / "responses.jsonl")
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            result: Any = {"protocol_sha256": protocol_sha256(), **human_status()}
        elif args.command == "run":
            result = run(args.bucket, submit=args.submit, spent_dollars=args.spent_dollars)
        elif args.command == "score-pilot":
            result = score_pilot(args.responses)
        else:
            result = {k: v for k, v in build_datasets(args.responses).items() if k != "lineage"}
    except MissingHumanVerdicts as error:
        print(f"blocked on the human review: {error}")
        return 3
    except (ValueError, RuntimeError) as error:
        print(f"stopped: {error}")
        return 2
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
