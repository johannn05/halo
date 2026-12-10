"""Wave G Pilot 1 re-scored with verifier v2 next to Pilot 1's v1, with the gold quarantine, and the verifier's
agreement on hand-labelled cases.

    python scripts/edgethink/wave_g_rescore.py pilot1 --out logs/wave_g/pilot1_rescore.json
    python scripts/edgethink/wave_g_rescore.py cases --out logs/wave_g/verifier_cases_agreement.json

Primary figures keep all 180 questions under both versions. Questions whose gold is quarantined (classes C, D and
E of ``logs/wave_g/disputed_29_classification.json``) leave the denominator only in the separately labelled
``conditional_excluding_quarantine`` figures. Scoring reuses ``wave_g_score`` unchanged, with the verifier version
selected by ``wave_g_verify.verifier_version``. Pilot 1's failed gate verdict is not revised by any of this.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import wave_g_score as score  # noqa: E402
import wave_g_verify as verify  # noqa: E402
from evaluation.parsing import parse_gemma4_thinking  # noqa: E402

RUN_DIR = REPO_ROOT / "artifacts" / "wave_g_23" / "phase1" / "pilot1"
ITEMS = REPO_ROOT / "artifacts" / "wave_g" / "pilot_180.jsonl"
TEACHER = REPO_ROOT / "logs" / "wave_g" / "teacher_pilot1" / "responses.jsonl"
CLASSIFICATION = REPO_ROOT / "logs" / "wave_g" / "disputed_29_classification.json"
CASES = REPO_ROOT / "configs" / "edgethink" / "wave_g_verifier_cases.json"
ORIGINAL_STUDENT = REPO_ROOT / "logs" / "wave_g" / "student_score.json"
ORIGINAL_YIELD = REPO_ROOT / "logs" / "wave_g" / "pilot_yield.json"
QUARANTINE_CLASSES = ("C", "D", "E")
GATE_VERDICT = "failed (Pilot 1, docs/RUN_LOG.md 2026-12-08); unchanged by this re-score"
FIGURES = ("round1_attempt_accuracy", "round1_pass_at_2", "student_success_yield", "nontrivial_on_round1")


def score_version(version: str, items: Mapping[str, Mapping[str, Any]], records: Mapping[str, Sequence[Mapping[str, Any]]],
                  responses: Sequence[Mapping[str, Any]], exclude: frozenset[str] = frozenset()) -> dict[str, Any]:  # fmt: skip
    """Pilot metrics with one verifier version over the questions not in ``exclude``."""
    kept = {q: item for q, item in items.items() if q not in exclude}
    kept_records = {name: [r for r in rows if r["id"].rsplit("#a", 1)[0] in kept] for name, rows in records.items()}
    kept_responses = [r for r in responses if str(r["id"]).removeprefix("teacher/") in kept]
    with verify.verifier_version(version):
        result = score.score_student(kept, kept_records)
        teacher = score.grade_teacher(kept, kept_responses)
    questions, attempts = result["questions"], result["attempts"]
    groups = [None, "stem", "math", *sorted({v["domain"] for v in questions.values()})]
    accepted_teacher = sorted(q for q, g in teacher.items() if g["accepted"])
    selection = score.select_accepted(questions, accepted_teacher)
    chosen = selection["student_easy_kept"] + selection["student_hard"] + selection["teacher"]
    return {
        "questions": len(questions),
        "summary": {str(g or "all"): {k: score.summarize(questions, attempts, g)[k] for k in FIGURES} for g in groups},
        "teacher": {"requested": len(kept_responses), "correct": sum(bool(g.get("correct")) for g in teacher.values()),
                    "accepted": len(accepted_teacher)},
        "accepted_after_easy_cap": {"total": selection["total"], "student_easy_kept": len(selection["student_easy_kept"]),
                                    "student_hard": len(selection["student_hard"]), "teacher": len(selection["teacher"]),
                                    "by_stratum": {s: sum(questions[q]["stratum"] == s for q in chosen) for s in ("stem", "math")},
                                    "rate": score.rate(selection["total"], len(questions))},
        "_attempts": attempts, "_teacher": teacher, "_questions": questions,
    }  # fmt: skip


def _public(block: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in block.items() if not k.startswith("_")}


def attempt_changes(old: Mapping[str, Any], new: Mapping[str, Any], items: Mapping[str, Mapping[str, Any]],
                    classes: Mapping[str, str]) -> dict[str, list[dict[str, Any]]]:  # fmt: skip
    """Student attempts and teacher answers whose correctness differs between the two versions."""
    changes: dict[str, list[dict[str, Any]]] = {"newly_correct": [], "newly_incorrect": []}
    for qid, rows in new["_attempts"].items():
        before = {(a["round"], a["attempt"]): a for a in old["_attempts"].get(qid, [])}
        for a in rows:
            b = before[(a["round"], a["attempt"])]
            if a["correct"] != b["correct"]:
                key = "newly_correct" if a["correct"] else "newly_incorrect"
                changes[key].append({"id": f"{qid}#a{a['attempt']}", "source": "student", "round": a["round"],
                                     "gold": items[qid]["gold"], "extracted": a["extracted"],
                                     "v1_reason": b.get("answer_reason"), "v2_reason": a.get("answer_reason"),
                                     "accepted_v2": a["accepted"], "gold_class": classes.get(qid)})  # fmt: skip
    for qid, graded in new["_teacher"].items():
        before = old["_teacher"][qid]
        if bool(graded.get("correct")) != bool(before.get("correct")):
            key = "newly_correct" if graded.get("correct") else "newly_incorrect"
            changes[key].append({"id": qid, "source": "teacher", "gold": items[qid]["gold"],
                                 "extracted": graded.get("extracted"), "accepted_v2": graded["accepted"],
                                 "v2_trace_reasons": graded.get("reasons"), "gold_class": classes.get(qid)})  # fmt: skip
    return changes


def noisy_golds(classification: Mapping[str, Any], items: Mapping[str, Mapping[str, Any]],
                new: Mapping[str, Any]) -> list[dict[str, Any]]:  # fmt: skip
    """Each class-C gold with its correction, and which teacher and student final answers verify (v2) against it."""
    rows = []
    for case in classification["cases"]:
        if case["class"] != "C":
            continue
        qid = case["id"]
        corrected = {**items[qid], "gold": case["corrected_gold"]}
        if corrected["answer_type"] == "numeric":
            corrected["gold_unit"] = verify.gold_quantity_v2(corrected)["unit"]
        teacher_text = score.teacher_completion(new["_teacher_responses"][qid])["text"] if qid in new["_teacher_responses"] else None
        students = [a for a in new["_attempts"].get(qid, [])]
        rows.append({
            "id": qid, "original_gold": case["original_gold"], "corrected_gold": case["corrected_gold"],
            "teacher_matches_corrected": bool(teacher_text) and verify.verify_answer_v2(corrected, teacher_text)["correct"],
            "student_attempts_matching_corrected": sum(verify.verify_answer_v2(corrected, a["text"])["correct"] for a in students
                                                       if isinstance(a.get("text"), str)),
            "student_attempts": len(students),
        })  # fmt: skip
    return rows


def _matches_original(v1: Mapping[str, Any]) -> dict[str, Any]:
    checks = {}
    if ORIGINAL_STUDENT.is_file():
        original = json.loads(ORIGINAL_STUDENT.read_text(encoding="utf-8"))["summary"]
        checks["student_summary"] = all(original[g][k] == v1["summary"][g][k] for g in original for k in FIGURES)
    if ORIGINAL_YIELD.is_file():
        original = json.loads(ORIGINAL_YIELD.read_text(encoding="utf-8"))
        checks["accepted_total"] = original["selection"]["total"] == v1["accepted_after_easy_cap"]["total"]
        checks["teacher_accepted"] = original["teacher"]["accepted"] == v1["teacher"]["accepted"]
    return checks


def pilot1(args: argparse.Namespace) -> int:
    items = {row["id"]: row for row in score.read_jsonl(Path(args.items))}
    records = score.load_run(Path(args.run_dir))
    responses = score.read_jsonl(Path(args.teacher))
    classification = json.loads(Path(args.classification).read_text(encoding="utf-8"))
    classes = {c["id"]: c["class"] for c in classification["cases"]}
    quarantine = frozenset(q for q, c in classes.items() if c in QUARANTINE_CLASSES)
    v1 = score_version("v1", items, records, responses)
    v2 = score_version("v2", items, records, responses)
    v2["_teacher_responses"] = {str(r["id"]).removeprefix("teacher/"): r for r in responses if not r.get("error")}
    conditional = {v: _public(score_version(v, items, records, responses, quarantine)) for v in ("v1", "v2")}
    changes = attempt_changes(v1, v2, items, classes)
    still = [{"id": c["id"], "teacher_answer": c["teacher_final_boxed"],
              "v2": verify.verify_answer_v2(items[c["id"]], score.teacher_completion(v2["_teacher_responses"][c["id"]])["text"])["reason"]}
             for c in classification["cases"] if c["class"] == "A"
             and not v2["_teacher"][c["id"]].get("correct")]  # fmt: skip
    body = {
        "note": __doc__.split("\n\n")[-1].strip(),
        "gate_verdict": GATE_VERDICT,
        "v1_reproduces_original": _matches_original(v1),
        "primary_all_180": {"v1_original": _public(v1), "v2_revised": _public(v2)},
        "conditional_excluding_quarantine": {"excluded": sorted(quarantine), "questions": 180 - len(quarantine), **conditional},
        "newly_recognized_equivalents": changes["newly_correct"],
        "newly_rejected_by_v2": changes["newly_incorrect"],
        "class_A_still_rejected_by_v2": still,
        "teacher_rejected_by_v2": {q: {"correct": g.get("correct"), "reasons": g.get("reasons"), "extracted": g.get("extracted"),
                                       "gold_class": classes.get(q)} for q, g in v2["_teacher"].items() if not g["accepted"]},
        "confirmed_noisy_golds": noisy_golds(classification, items, v2),
        "quarantined": {q: classes[q] for q in sorted(quarantine)},
    }  # fmt: skip
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: body[k] for k in ("v1_reproduces_original", "gate_verdict")}, indent=2))
    for name in ("v1_original", "v2_revised"):
        block = body["primary_all_180"][name]
        print(name, {g: block["summary"][g]["round1_attempt_accuracy"]["rate"] for g in block["summary"]},
              "accepted", block["accepted_after_easy_cap"]["total"])  # fmt: skip
    return 0


def case_completion(case: Mapping[str, Any], records: Mapping[str, Mapping[str, Any]]) -> Optional[str]:
    """The held-out case's real round-1 completion text."""
    record = records.get(case["case_id"])
    return record.get("text") if record else None


def agreement(cases: Sequence[Mapping[str, Any]], items: Mapping[str, Mapping[str, Any]],
              records: Mapping[str, Mapping[str, Any]], version: str) -> dict[str, Any]:  # fmt: skip
    """False accepts and false rejects of one verifier version against hand labels (``tolerance_only`` counts as a
    label the verifier should accept)."""
    implementation = {"v1": verify.verify_answer_v1, "v2": verify.verify_answer_v2}[version]
    rows, false_accepts, false_rejects = [], [], []
    for case in cases:
        result = implementation(items[case["item_id"]], case_completion(case, records))
        should = case["label"] in ("correct", "tolerance_only")
        rows.append({"case_id": case["case_id"], "label": case["label"], "accepted": result["correct"], "reason": result["reason"]})
        if result["correct"] and not should:
            false_accepts.append(case["case_id"])
        if should and not result["correct"]:
            false_rejects.append(case["case_id"])
    positives = sum(c["label"] in ("correct", "tolerance_only") for c in cases)
    return {"cases": len(cases), "should_accept": positives, "should_reject": len(cases) - positives,
            "agreement": score.rate(len(cases) - len(false_accepts) - len(false_rejects), len(cases)),
            "false_accepts": false_accepts, "false_rejects": false_rejects, "rows": rows}  # fmt: skip


def development(cases: Sequence[Mapping[str, Any]], items: Mapping[str, Mapping[str, Any]], version: str) -> dict[str, Any]:
    """The 29 development cases: whether each teacher answer meets its class expectation (D/E excluded)."""
    implementation = {"v1": verify.verify_answer_v1, "v2": verify.verify_answer_v2}[version]
    met, missed = [], []
    for case in cases:
        if case["expected"] == "excluded":
            continue
        accepted = implementation(items[case["id"]], f"<|channel>thought\nx<channel|>\\boxed{{{case['answer']}}}")["correct"]
        ok = accepted if case["expected"] == "accept" else not accepted
        (met if ok else missed).append(case["id"])
    return {"meets_expectation": score.rate(len(met), len(met) + len(missed)), "missed": missed}


def cases_report(args: argparse.Namespace) -> int:
    items = {row["id"]: row for row in score.read_jsonl(Path(args.items))}
    records = {r["id"]: r for r in score.read_jsonl(Path(args.run_dir) / "round1.completions.jsonl")}
    config = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    for case in config["heldout_cases"]:
        text = case_completion(case, records)
        answer = parse_gemma4_thinking(text or "").answer_text if text else None
        if case["answer_type"] != "mcq" and (answer is None or case["final_answer"] not in answer):
            raise ValueError(f"held-out case {case['case_id']} does not match its completion")
    body = {
        "caveat": "development_cases were used to build verifier v2 and are not an independent accuracy estimate; "
                  "heldout_cases were selected by salted hash and labelled by hand before any verifier ran on them.",
        "heldout": {v: agreement(config["heldout_cases"], items, records, v) for v in verify.VERIFIER_VERSIONS},
        "development": {v: development(config["development_cases"], items, v) for v in verify.VERIFIER_VERSIONS},
    }  # fmt: skip
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for v in verify.VERIFIER_VERSIONS:
        h = body["heldout"][v]
        print(v, "held-out agreement", h["agreement"], "false accepts", h["false_accepts"], "false rejects", h["false_rejects"])
        print(v, "development", body["development"][v])
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("pilot1")
    p.add_argument("--run-dir", default=str(RUN_DIR))
    p.add_argument("--items", default=str(ITEMS))
    p.add_argument("--teacher", default=str(TEACHER))
    p.add_argument("--classification", default=str(CLASSIFICATION))
    p.add_argument("--out", required=True)
    c = commands.add_parser("cases")
    c.add_argument("--run-dir", default=str(RUN_DIR))
    c.add_argument("--items", default=str(ITEMS))
    c.add_argument("--cases", default=str(CASES))
    c.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    return {"pilot1": pilot1, "cases": cases_report}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
