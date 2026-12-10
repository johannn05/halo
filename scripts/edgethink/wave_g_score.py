"""Wave G Phase 1 scoring: student rollouts graded locally, adaptive yields, teacher candidates and corrections,
accepted examples and the reproducible audit sample.

    python scripts/edgethink/wave_g_score.py student --run-dir <job dir> --out logs/wave_g/student_score.json
    python scripts/edgethink/wave_g_score.py teacher-items --score logs/wave_g/student_score.json --out <items.jsonl>
    python scripts/edgethink/wave_g_score.py combine --score ... --teacher <responses.jsonl> --out logs/wave_g/pilot_yield.json

Every attempt is graded again here with ``wave_g_verify`` (the job's grades only routed). An attempt is *accepted*
when its final answer verifies and its trace passes every check; a question is a student success when one of its
attempts is accepted, and contributes its shortest accepted attempt. Rates are given with their denominators:
round-1 numbers cover every question, round-2 numbers only the questions routed to expansion, so no pass@4 of the
whole pool is reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import wave_g_rollouts as rollouts  # noqa: E402
import wave_g_verify as verify  # noqa: E402

ROUNDS = ("round1", "round2", "diagnostic")
EASY_SHARE_CAP = 0.25
AUDIT_SIZE = 20
AUDIT_SALT = "edgethink/wave_g/audit/v1:"
EASY_SALT = "edgethink/wave_g/easy-cap/v1:"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def salted_order(ids: Iterable[str], salt: str) -> list[str]:
    return sorted(ids, key=lambda i: hashlib.sha256((salt + i).encode("utf-8")).hexdigest())


def grade(item: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """One attempt graded: the answer, the trace checks, and whether it is accepted as supervision."""
    if "error" in record or not isinstance(record.get("text"), str):
        return {"correct": False, "accepted": False, "tokens": 0, "reasons": ["request failed"], "extracted": None}
    answer = verify.verify_answer(item, record["text"])
    trace = verify.trace_checks(item, record)
    return {
        "correct": bool(answer["correct"]), "accepted": bool(answer["correct"]) and bool(trace["ok"]),
        "extracted": answer.get("extracted"), "answer_reason": answer.get("reason"),
        "reasons": list(trace["reasons"]), "tokens": int(record.get("num_tokens") or 0),
        "truncated": bool(record.get("truncated")),
    }  # fmt: skip


def rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {"n": numerator, "of": denominator, "rate": round(numerator / denominator, 4) if denominator else None}


def score_student(items: Mapping[str, Mapping[str, Any]], records: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Per-question attempts graded, round by round, and the pilot's student metrics."""
    attempts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for name in ROUNDS:
        for record in records.get(name, ()):
            qid, k = record["id"].rsplit("#a", 1)
            attempts[qid].append({"round": name, "attempt": int(k), **grade(items[qid], record),
                                  "text": record.get("text")})  # fmt: skip
    questions = {}
    for qid, item in items.items():
        rows = sorted(attempts.get(qid, []), key=lambda a: a["attempt"])
        first = [a for a in rows if a["attempt"] < rollouts.LIMITS["round1_attempts"]]
        later = [a for a in rows if a["round"] == "round2"]
        accepted = [a for a in rows if a["accepted"]]
        questions[qid] = {
            "stratum": item["stratum"], "domain": item["domain"], "attempts": len(rows),
            "round1_correct": sum(a["correct"] for a in first), "round1_route": rollouts.route(
                [{"correct": a["correct"], "complete": not a.get("truncated"), "extracted": a["extracted"]} for a in first]
            ) if len(first) == 2 else None,
            "expanded": bool(later), "round2_correct": sum(a["correct"] for a in later),
            "diagnostic_correct": sum(a["correct"] for a in rows if a["round"] == "diagnostic"),
            "any_correct": any(a["correct"] for a in rows), "student_success": bool(accepted),
            "best": min(accepted, key=lambda a: (a["tokens"], a["attempt"])) if accepted else None,
        }  # fmt: skip
    return {"questions": questions, "attempts": attempts}


def summarize(questions: Mapping[str, Mapping[str, Any]], attempts: Mapping[str, Sequence[Mapping[str, Any]]],
              group: Optional[str] = None) -> dict[str, Any]:  # fmt: skip
    """Metrics for one group (``None``: all; a stratum; or a domain)."""
    ids = [q for q, v in questions.items() if group is None or group in (v["stratum"], v["domain"])]
    first = [a for q in ids for a in attempts.get(q, []) if a["round"] == "round1"]
    expanded = [q for q in ids if questions[q]["expanded"]]
    one = [q for q in expanded if questions[q]["round1_correct"] == 1]
    zero = [q for q in expanded if questions[q]["round1_correct"] == 0]
    correct_attempts = [a for q in ids for a in attempts.get(q, []) if a["correct"]]
    every = [a for q in ids for a in attempts.get(q, [])]
    return {
        "questions": len(ids),
        "round1_attempt_accuracy": rate(sum(a["correct"] for a in first), len(first)),
        "round1_pass_at_2": rate(sum(questions[q]["round1_correct"] >= 1 for q in ids), len(ids)),
        "round1_both_correct": rate(sum(questions[q]["round1_correct"] == 2 for q in ids), len(ids)),
        "nontrivial_on_round1": rate(sum(questions[q]["round1_correct"] < 2 for q in ids), len(ids)),
        "routing": dict(Counter(questions[q]["round1_route"] for q in ids)),
        "expansion_success_one_correct": rate(sum(questions[q]["round2_correct"] >= 1 for q in one), len(one)),
        "expansion_success_zero_correct": rate(sum(questions[q]["round2_correct"] >= 1 for q in zero), len(zero)),
        "student_success_yield": rate(sum(questions[q]["student_success"] for q in ids), len(ids)),
        "any_correct": rate(sum(questions[q]["any_correct"] for q in ids), len(ids)),
        "trajectory_acceptance_of_correct": rate(sum(a["accepted"] for a in correct_attempts), len(correct_attempts)),
        "trajectory_acceptance_of_all": rate(sum(a["accepted"] for a in every), len(every)),
        "rejection_reasons_of_correct": dict(Counter(r for a in correct_attempts if not a["accepted"] for r in a["reasons"])),
        "generated_tokens": sum(a["tokens"] for a in every),
        "mean_tokens_correct": round(sum(a["tokens"] for a in correct_attempts) / max(len(correct_attempts), 1)),
        "mean_tokens_incorrect": round(sum(a["tokens"] for a in every if not a["correct"])
                                       / max(sum(not a["correct"] for a in every), 1)),
    }  # fmt: skip


def select_accepted(questions: Mapping[str, Mapping[str, Any]], teacher_accepted: Sequence[str] = ()) -> dict[str, Any]:
    """Accepted new examples: each student success's shortest accepted attempt and each verified teacher correction,
    with easily solved questions (both round-1 attempts correct) held to ``EASY_SHARE_CAP`` of the total by a
    salted-hash order fixed before any outcome was seen."""
    students = [q for q, v in questions.items() if v["student_success"]]
    easy = [q for q in students if questions[q]["round1_correct"] == 2]
    hard = [q for q in students if q not in set(easy)]
    others = len(hard) + len(teacher_accepted)
    # easy / (easy + others) <= cap  <=>  easy <= cap * others / (1 - cap)
    room = int(EASY_SHARE_CAP * others / (1 - EASY_SHARE_CAP))
    kept_easy = salted_order(easy, EASY_SALT)[:room]
    return {"student_easy_kept": sorted(kept_easy), "student_easy_dropped": sorted(set(easy) - set(kept_easy)),
            "student_hard": sorted(hard), "teacher": sorted(teacher_accepted),
            "total": len(kept_easy) + others}  # fmt: skip


def teacher_completion(response: Mapping[str, Any]) -> dict[str, Any]:
    """A teacher answer laid out as a native completion so the student's verifier and trace checks apply."""
    reasoning, answer = str(response.get("reasoning") or ""), str(response.get("answer") or "")
    text = f"<|channel>thought\n{reasoning}<channel|>{answer}"
    return {"text": text, "truncated": response.get("finish_reason") == "length",
            "finish_reason": response.get("finish_reason"), "num_tokens": int((response.get("usage") or {}).get("completion_tokens") or 0)}  # fmt: skip


def grade_teacher(items: Mapping[str, Mapping[str, Any]], responses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Each teacher response: answer verified against the gold, trace checks without the student's token cap."""
    graded = {}
    for response in responses:
        qid = str(response["id"]).removeprefix("teacher/")
        if response.get("error"):
            graded[qid] = {"accepted": False, "reasons": ["request failed"]}
            continue
        completion = teacher_completion(response)
        answer = verify.verify_answer(items[qid], completion["text"])
        trace = verify.trace_checks(items[qid], completion)
        reasons = [r for r in trace["reasons"] if r != "over_token_cap"]
        graded[qid] = {"correct": bool(answer["correct"]), "accepted": bool(answer["correct"]) and not reasons,
                       "reasons": reasons, "extracted": answer.get("extracted"), "tokens": completion["num_tokens"],
                       "cost_usd": response.get("cost_usd")}  # fmt: skip
    return graded


def audit_sample(selection: Mapping[str, Any], size: int = AUDIT_SIZE) -> list[dict[str, str]]:
    """``size`` accepted examples, stratified by supervision type in proportion (at least a quarter teacher rows when
    there are enough), each type in salted-hash order."""
    student = salted_order(selection["student_easy_kept"] + selection["student_hard"], AUDIT_SALT)
    teacher = salted_order(selection["teacher"], AUDIT_SALT)
    total = len(student) + len(teacher)
    if not total:
        return []
    n_teacher = min(len(teacher), max(round(size * len(teacher) / total), min(len(teacher), size // 4)))
    n_student = min(len(student), size - n_teacher)
    return [{"id": q, "type": "A_student"} for q in student[:n_student]] + [
        {"id": q, "type": "B_teacher"} for q in teacher[:n_teacher]
    ]


def load_run(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    return {name: read_jsonl(run_dir / f"{name}.completions.jsonl") for name in ROUNDS
            if (run_dir / f"{name}.completions.jsonl").exists()}  # fmt: skip


def student(args: argparse.Namespace) -> int:
    items = {row["id"]: row for row in read_jsonl(Path(args.items))}
    result = score_student(items, load_run(Path(args.run_dir)))
    questions, attempts = result["questions"], result["attempts"]
    groups = [None, "stem", "math", *sorted({v["domain"] for v in questions.values()})]
    body = {
        "note": __doc__.split("\n\n")[-1].strip(),
        "summary": {str(g or "all"): summarize(questions, attempts, g) for g in groups},
        "rounds_tokens": {name: sum(a["tokens"] for rows in attempts.values() for a in rows if a["round"] == name)
                          for name in ROUNDS},  # fmt: skip
        "questions": {q: {k: v for k, v in rec.items() if k != "best"} | {
            "best": None if rec["best"] is None else {k: rec["best"][k] for k in ("round", "attempt", "tokens")}}
            for q, rec in questions.items()},  # fmt: skip
        "teacher_candidates": sorted(q for q, v in questions.items() if not v["student_success"]),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(body["summary"]["all"], indent=2))
    return 0


def teacher_items(args: argparse.Namespace) -> int:
    """The teacher's input: id and question text only (multiple choice with its lettered options); never the gold."""
    items = {row["id"]: row for row in read_jsonl(Path(args.items))}
    score = json.loads(Path(args.score).read_text(encoding="utf-8"))
    rows = []
    for qid in score["teacher_candidates"]:
        item = items[qid]
        question = item.get("problem") or item["question"]
        if item["answer_type"] == "mcq":
            letters = "ABCDEFGHIJ"
            question += "\n\n" + "\n".join(f"({letters[i]}) {o}" for i, o in enumerate(item["options"]))
            question += "\n\nAnswer with the letter of the correct option."
        rows.append({"id": qid, "question": question})
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} teacher items written to {args.out}")
    return 0


def combine(args: argparse.Namespace) -> int:
    items = {row["id"]: row for row in read_jsonl(Path(args.items))}
    score = json.loads(Path(args.score).read_text(encoding="utf-8"))
    questions = score["questions"]
    responses = read_jsonl(Path(args.teacher)) if args.teacher else []
    teacher = grade_teacher(items, responses)
    accepted_teacher = sorted(q for q, g in teacher.items() if g["accepted"])
    selection = select_accepted(questions, accepted_teacher)
    by_stratum = {s: sum(questions[q]["stratum"] == s for q in selection["student_easy_kept"] + selection["student_hard"]
                         + selection["teacher"]) for s in ("stem", "math")}  # fmt: skip
    body = {
        "teacher": {"requested": len(responses), "accepted": len(accepted_teacher),
                    "yield_of_requested": rate(len(accepted_teacher), len(responses)),
                    "rejection_reasons": dict(Counter(r for g in teacher.values() if not g["accepted"]
                                                      for r in g.get("reasons", []) or ["wrong answer"])),
                    "graded": teacher},  # fmt: skip
        "selection": selection,
        "unique_verified_question_acceptance": rate(len({*selection["student_easy_kept"], *selection["student_hard"],
                                                          *selection["teacher"]}), len(questions)),  # fmt: skip
        "unique_verified_any": rate(len({q for q, v in questions.items() if v["student_success"]} | set(accepted_teacher)),
                                    len(questions)),  # fmt: skip
        "accepted_by_stratum": by_stratum,
        "audit_sample": audit_sample(selection),
    }
    Path(args.out).write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in body.items() if k not in ("teacher", "selection")}, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    default_items = str(REPO_ROOT / "artifacts" / "wave_g" / "pilot_180.jsonl")
    s = commands.add_parser("student")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--items", default=default_items)
    s.add_argument("--out", required=True)
    t = commands.add_parser("teacher-items")
    t.add_argument("--score", required=True)
    t.add_argument("--items", default=default_items)
    t.add_argument("--out", required=True)
    c = commands.add_parser("combine")
    c.add_argument("--score", required=True)
    c.add_argument("--items", default=default_items)
    c.add_argument("--teacher", default=None)
    c.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    return {"student": student, "teacher-items": teacher_items, "combine": combine}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
